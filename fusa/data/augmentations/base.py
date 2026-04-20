import abc
import copy
import logging
import music21
import traceback # For more detailed error logging

class BaseAugmentationM21(abc.ABC):
    """
    Abstract base class for augmentations operating directly on
    music21.stream.Score or music21.stream.Part objects.
    """
    def __init__(self, name: str):
        if not name or not isinstance(name, str):
             raise ValueError("Augmentation name must be a non-empty string.")
        self._name = name

    @property
    def name(self) -> str:
        """The name of the augmentation, used for file naming and metadata."""
        return self._name

    @abc.abstractmethod
    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None:
        """
        The main logic of the augmentation. This abstract method MUST be implemented.
        It receives a **copy** of the original music21 fragment Score object.
        Implementations should modify this copy directly or create a new object.

        Args:
            score: A music21.stream.Score (or Part) object representing the musical fragment.
                   This object is already a copy passed by __call__.

        Returns:
            A tuple (music21_object, metadata_dict) if the augmentation was successful,
            or None if it was not applied or failed.
            The metadata_dict MUST include a 'type' key with the augmentation name (self.name).
            It's recommended to include augmentation-specific parameters as well.
        """
        raise NotImplementedError("Subclasses must implement the 'apply' method.")

    def __call__(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None:
        """
        Public entry point to apply the augmentation safely.
        Handles deep copying of the input score and top-level exception catching.
        """
        if not isinstance(score, music21.stream.Score):
             logging.error(f"Augmentation '{self.name}' received an object of type {type(score)}, expected music21.stream.Score.")
             return None

        try:
            # Use deepcopy for safety with music21 objects, as modifications can be complex.
            # Shallow copy (copy.copy) might be faster but riskier if augmentations modify nested elements.
            score_copy = copy.deepcopy(score)
            logging.debug(f"Applying augmentation '{self.name}'...")
            result = self.apply(score_copy)
            if result:
                 augmented_score, metadata = result
                 # Basic validation of the result
                 if not isinstance(augmented_score, (music21.stream.Score, music21.stream.Part)):
                      logging.error(f"Augmentation '{self.name}' did not return a valid music21 Score/Part object, got {type(augmented_score)}")
                      return None
                 if not isinstance(metadata, dict) or 'type' not in metadata:
                      logging.error(f"Augmentation '{self.name}' metadata is missing the required 'type' key.")
                      # Attempt to fix it
                      if isinstance(metadata, dict):
                           metadata['type'] = self.name
                      else:
                           metadata = {'type': self.name, 'error': 'Metadata was not a dict'}
                      # Decide whether to proceed with potentially faulty metadata or fail
                      # return None # Option to fail strictly
                 elif metadata['type'] != self.name:
                     logging.warning(f"Augmentation '{self.name}' metadata 'type' ('{metadata.get('type')}') does not match augmentation name. Using '{self.name}'.")
                     metadata['type'] = self.name # Ensure consistency

                 logging.debug(f"Augmentation '{self.name}' applied successfully.")
                 return augmented_score, metadata
            else:
                 logging.debug(f"Augmentation '{self.name}' apply() method returned None.")
                 return None

        except Exception as e:
            # Provide more detailed traceback in debug mode
            logging.error(f"Exception occurred while applying augmentation '{self.name}': {e}", exc_info=True)
            # You could print traceback.format_exc() here if needed for deeper debugging
            return None