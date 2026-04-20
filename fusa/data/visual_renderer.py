import subprocess
import logging
import time
from pathlib import Path
from fusa.config import AppConfig
from fusa.exceptions import VerovioError, VerovioNotFoundError

class VerovioRenderer:
    """
    Render MusicXML to PNG by going through SVG (Verovio -> SVG -> PNG).
    Includes retries to handle filesystem consistency delays in HPC environments.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self._check_executable()

    def _check_executable(self):
        """Verify that the Verovio executable exists."""
        logging.debug(f"[VerovioRenderer] Checking Verovio at: {self.config.VEROVIO_EXECUTABLE}")
        if not self.config.VEROVIO_EXECUTABLE.is_file():
            raise VerovioNotFoundError(
                f"Verovio executable not found at: '{self.config.VEROVIO_EXECUTABLE}'"
            )
        if not self.config.VEROVIO_RESOURCE_PATH.exists():
            logging.warning(
                f"[VerovioRenderer] Resource path not found: {self.config.VEROVIO_RESOURCE_PATH}. "
                f"Use -r or set VEROVIO_RESOURCE_PATH in config."
            )

    def render(self, musicxml_path: Path, output_image_path: Path):
        """
        1) Use Verovio to convert MusicXML/MXL to a temporary SVG.
        2) Use CairoSVG to convert the SVG to PNG (with white background).
        
        Includes a retry mechanism for filesystem delays.
        """
        intermediate_svg_path = output_image_path.with_suffix(".svg")
        command = [
            str(self.config.VEROVIO_EXECUTABLE),
            "-r", str(self.config.VEROVIO_RESOURCE_PATH),
            "--footer", "none",
            "--header", "none",
            "--page-height", "1500",
            "--page-width", "1500",
            "--adjust-page-height",
            # NOTE: No --font options! Verovio embeds Unicode chars that rsvg-convert
            # can render with system-installed SMuFL fonts (Bravura, Leipzig in ~/.fonts)
            "-t", "svg",
            "-o", str(intermediate_svg_path),
            str(musicxml_path),
        ]

        max_retries = 3
        last_exception = None

        for attempt in range(max_retries):
            try:
                logging.info(f"[VerovioRenderer] Rendering SVG (Attempt {attempt + 1}/{max_retries}): {musicxml_path.name} -> {intermediate_svg_path.name}")
                logging.debug(f"[VerovioRenderer] Command: {' '.join(command)}")

                # 1. Render SVG
                result = subprocess.run(
                    command, check=True, capture_output=True, text=True, timeout=60,
                )
                
                if result.stdout: logging.debug(f"[VerovioRenderer] stdout:\n{result.stdout}")
                if result.stderr: logging.debug(f"[VerovioRenderer] stderr:\n{result.stderr}")

                # 2. Convert SVG -> PNG using rsvg-convert (better embedded font support than cairosvg)
                logging.info(f"[VerovioRenderer] Converting SVG->PNG: {intermediate_svg_path.name} -> {output_image_path.name}")
                
                # Use rsvg-convert instead of cairosvg for better embedded font support
                rsvg_command = [
                    "rsvg-convert",
                    "--background-color", "white",
                    "--format", "png",
                    "--output", str(output_image_path),
                    str(intermediate_svg_path)
                ]
                
                rsvg_result = subprocess.run(
                    rsvg_command, check=True, capture_output=True, text=True, timeout=30
                )
                
                if rsvg_result.stderr:
                    logging.debug(f"[VerovioRenderer] rsvg-convert stderr: {rsvg_result.stderr}")
                
                logging.debug(f"[VerovioRenderer] PNG written: {output_image_path}")

                # 3. Success — clear exception and exit retry loop
                last_exception = None
                break 

            except subprocess.CalledProcessError as e:
                last_exception = VerovioError(
                    f"Verovio (MXL->SVG) failed (Attempt {attempt + 1}) while processing '{musicxml_path.name}'. Error: {e.stderr}"
                )
                logging.warning(f"[VerovioRenderer] Verovio failed for '{musicxml_path.name}' (Attempt {attempt + 1}):\n{e.stderr}")
            
            except subprocess.TimeoutExpired as e:
                last_exception = VerovioError(
                    f"Rendering timed out (Attempt {attempt + 1}) while processing '{musicxml_path.name}'."
                )
                logging.warning(f"[VerovioRenderer] Rendering timeout for '{musicxml_path.name}' (Attempt {attempt + 1})")
            
            except subprocess.CalledProcessError as rsvg_e:
                last_exception = VerovioError(
                    f"rsvg-convert (SVG->PNG) failed (Attempt {attempt + 1}) for '{musicxml_path.name}'. Error: {rsvg_e.stderr}"
                )
                logging.warning(f"[VerovioRenderer] rsvg-convert failed for '{musicxml_path.name}' (Attempt {attempt + 1}):\n{rsvg_e.stderr}")
            
            except Exception as e:
                last_exception = VerovioError(
                    f"SVG->PNG conversion failed (Attempt {attempt + 1}) for '{musicxml_path.name}'. Error: {e}"
                )
                logging.exception(f"[VerovioRenderer] SVG->PNG conversion failed for '{musicxml_path.name}' (Attempt {attempt + 1})")
            
            finally:
                if intermediate_svg_path.exists():
                    try:
                        intermediate_svg_path.unlink()
                        logging.debug(f"[VerovioRenderer] Removed temp SVG: {intermediate_svg_path}")
                    except Exception:
                        logging.warning(f"[VerovioRenderer] Could not remove temp SVG: {intermediate_svg_path}")

            sleep_time = 0.5 * (attempt + 1)
            logging.warning(f"[VerovioRenderer] Waiting {sleep_time}s before retrying...")
            time.sleep(sleep_time)
        
        if last_exception:
            logging.error(f"[VerovioRenderer] All {max_retries} attempts failed for '{musicxml_path.name}'.")
            raise last_exception