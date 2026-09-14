from abc import ABC, abstractmethod
from typing import Iterable

from lightning import pytorch as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from chemprop.models.model import MPNN
from chemprop.utils.registry import ClassRegistry


class UncertaintyEstimator(ABC):

    @abstractmethod
    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        pass


UncertaintyEstimatorRegistry = ClassRegistry[UncertaintyEstimator]()


@UncertaintyEstimatorRegistry.register("none")
class NoUncertaintyEstimator(UncertaintyEstimator):
    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        predss = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            predss.append(preds)
        return torch.stack(predss), None


@UncertaintyEstimatorRegistry.register("mve")
class MVEEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        mves = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            mves.append(preds)
        mves = torch.stack(mves, dim=0)
        mean, var = mves.unbind(dim=-1)
        return mean, var


@UncertaintyEstimatorRegistry.register("ensemble")
class EnsembleEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        if len(models) <= 1:
            raise ValueError(
                "Ensemble method for uncertainty is only available when multiple models are provided."
            )
        ensemble_preds = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            ensemble_preds.append(preds)
        stacked_preds = torch.stack(ensemble_preds).float()
        vars = torch.var(stacked_preds, dim=0, correction=0).unsqueeze(0)
        return stacked_preds, vars


@UncertaintyEstimatorRegistry.register("classification")
class ClassEstimator(UncertaintyEstimator):
    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        predss = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            predss.append(preds)
        return torch.stack(predss), torch.stack(predss)


@UncertaintyEstimatorRegistry.register("evidential-total")
class EvidentialTotalEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        uncs = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            uncs.append(preds)
        uncs = torch.stack(uncs)
        mean, v, alpha, beta = uncs.unbind(-1)
        total_uncs = (1 + 1 / v) * (beta / (alpha - 1))
        return mean, total_uncs


@UncertaintyEstimatorRegistry.register("evidential-epistemic")
class EvidentialEpistemicEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        uncs = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            uncs.append(preds)
        uncs = torch.stack(uncs)
        mean, v, alpha, beta = uncs.unbind(-1)
        epistemic_uncs = (1 / v) * (beta / (alpha - 1))
        return mean, epistemic_uncs


@UncertaintyEstimatorRegistry.register("evidential-aleatoric")
class EvidentialAleatoricEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        uncs = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            uncs.append(preds)
        uncs = torch.stack(uncs)
        mean, _, alpha, beta = uncs.unbind(-1)
        aleatoric_uncs = beta / (alpha - 1)
        return mean, aleatoric_uncs


@UncertaintyEstimatorRegistry.register("dropout")
class DropoutEstimator(UncertaintyEstimator):

    def __init__(self, ensemble_size: int, dropout: None | float = None):
        self.ensemble_size = ensemble_size
        self.dropout = dropout

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        meanss, varss = [], []
        for model in models:
            self._setup_model(model)
            individual_preds = []

            for _ in range(self.ensemble_size):
                predss = trainer.predict(model, dataloader)
                preds = torch.concat(predss, 0)
                individual_preds.append(preds)

            stacked_preds = torch.stack(individual_preds, dim=0).float()
            means = torch.mean(stacked_preds, dim=0).unsqueeze(0)
            vars = torch.var(stacked_preds, dim=0, correction=0)
            self._restore_model(model)
            meanss.append(means)
            varss.append(vars)
        return torch.stack(meanss), torch.stack(varss)

    def _setup_model(self, model):
        model._predict_step = model.predict_step
        model.predict_step = self._predict_step(model)
        model.apply(self._change_dropout)

    def _restore_model(self, model):
        model.predict_step = model._predict_step
        del model._predict_step
        model.apply(self._restore_dropout)

    def _predict_step(self, model):
        def _wrapped_predict_step(*args, **kwargs):
            model.apply(self._activate_dropout)
            return model._predict_step(*args, **kwargs)

        return _wrapped_predict_step

    def _activate_dropout(self, module):
        if isinstance(module, torch.nn.Dropout):
            module.train()

    def _change_dropout(self, module):
        if isinstance(module, torch.nn.Dropout):
            module._p = module.p
            if self.dropout:
                module.p = self.dropout

    def _restore_dropout(self, module):
        if isinstance(module, torch.nn.Dropout):
            if hasattr(module, "_p"):
                module.p = module._p
                del module._p


@UncertaintyEstimatorRegistry.register("classification-dirichlet")
class ClassificationDirichletEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        uncs = []
        for model in models:
            preds = torch.concat(trainer.predict(model, dataloader), 0)
            uncs.append(preds)
        uncs = torch.stack(uncs, dim=0)
        y, u = uncs.unbind(dim=-1)
        return y, u


@UncertaintyEstimatorRegistry.register("multiclass-dirichlet")
class MulticlassDirichletEstimator(UncertaintyEstimator):

    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        preds = []
        uncs = []
        for model in models:
            self._setup_model(model)
            output = torch.concat(trainer.predict(model, dataloader), 0)
            self._restore_model(model)
            preds.append(output[..., :-1])
            uncs.append(output[..., -1])
        preds = torch.stack(preds, 0)
        uncs = torch.stack(uncs, 0)

        return preds, uncs

    def _setup_model(self, model):
        model.predictor._forward = model.predictor.forward
        model.predictor.forward = self._forward.__get__(model.predictor, model.predictor.__class__)

    def _restore_model(self, model):
        model.predictor.forward = model.predictor._forward
        del model.predictor._forward

    def _forward(self, Z: Tensor) -> Tensor:
        alpha = self.train_step(Z)

        u = alpha.shape[2] / alpha.sum(-1, keepdim=True)
        Y = alpha / alpha.sum(-1, keepdim=True)

        return torch.concat([Y, u], -1)


@UncertaintyEstimatorRegistry.register("quantile-regression")
class QuantileRegressionEstimator(UncertaintyEstimator):
    def __call__(
        self, dataloader: DataLoader, models: Iterable[MPNN], trainer: pl.Trainer
    ) -> tuple[Tensor, Tensor]:
        individual_preds = []
        for model in models:
            predss = trainer.predict(model, dataloader)
            individual_preds.append(torch.concat(predss, 0))
        stacked_preds = torch.stack(individual_preds).float()
        mean, interval = stacked_preds.unbind(2)
        return mean, interval
