"""Deterministic trial-level stopping state, replayable from completed results."""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass
class TrialStopping:
    max_trials: int
    minimum_trials: int = 1
    patience: int | None = None
    relative_improvement: float = 0.
    absolute_improvement: float = 0.  # legacy optional setting, not used by default
    target_loss: float | None = None
    completed: int = 0
    stagnant: int = 0
    best_loss: float = math.inf
    reference_loss: float = math.inf

    def __post_init__(self):
        if type(self.max_trials) is not int or type(self.minimum_trials) is not int or not 1<=self.minimum_trials<=self.max_trials:
            raise ValueError('Require integer 1 <= minimum_trials <= max_trials')
        if self.patience is not None and (type(self.patience) is not int or self.patience<1):
            raise ValueError('Patience must be a positive integer')
        if not math.isfinite(self.relative_improvement) or not 0<=self.relative_improvement<=1:
            raise ValueError('Relative improvement must be a fraction between 0 and 1')
        if not math.isfinite(self.absolute_improvement) or self.absolute_improvement<0:
            raise ValueError('Absolute improvement must be finite and nonnegative')
        if self.target_loss is not None and (not math.isfinite(self.target_loss) or self.target_loss<0):
            raise ValueError('Target loss must be finite and nonnegative')

    @classmethod
    def from_settings(cls,settings):
        return cls(max_trials=settings['trials'],minimum_trials=settings.get('minimum_trials',1),
                   patience=settings.get('no_improvement_patience'),
                   relative_improvement=settings.get('minimum_relative_loss_improvement',0.),
                   absolute_improvement=settings.get('minimum_loss_improvement',0.),
                   target_loss=settings.get('target_loss'))

    def observe(self,value: float) -> None:
        """Count a finite COMPLETE trial, including the recorded-origin baseline.

        The reference is the best loss at the last significant improvement.
        Subthreshold improvements accumulate until their total reaches the
        configured threshold. Equal losses never reset patience, including zero.
        """
        if not math.isfinite(value):raise ValueError('Completed trial loss must be finite')
        self.completed+=1
        self.best_loss=min(self.best_loss,float(value))
        if self.completed==1:
            self.reference_loss=self.best_loss;self.stagnant=0;return
        required=max(self.absolute_improvement,self.relative_improvement*abs(self.reference_loss))
        if self.best_loss<self.reference_loss and self.best_loss<=self.reference_loss-required:
            self.reference_loss=self.best_loss;self.stagnant=0
        else:self.stagnant+=1

    @property
    def reason(self) -> str | None:
        if self.completed>=self.max_trials:return 'trial_limit'
        if self.completed<self.minimum_trials:return None
        if self.target_loss is not None and self.best_loss<=self.target_loss:return 'target_loss_reached'
        if self.patience is not None and self.stagnant>=self.patience:return 'loss_plateau'
        return None
