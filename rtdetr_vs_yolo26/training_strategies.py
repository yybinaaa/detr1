"""Compose RT-DETR training and deployment behavior on one TrainingHooks instance."""
from functools import wraps

import common


def on_build(hooks, transform):
    """Apply a model transformation after earlier ones, preserving the trainer's other outputs."""
    previous = hooks.build

    @wraps(previous)
    def build(name):
        model, criterion, post, args = previous(name)
        return transform(model), criterion, post, args

    hooks.build = build


def distillation(hooks, exp):
    import distill

    spec = exp['distill']
    distiller = distill.Distiller(spec, state_path=hooks.paths.config_dir.parent / 'distill_gam.json',
                                  isolate_teacher_init='pa18' in exp)
    hooks.forward = distiller.wrap_forward(hooks.forward)
    hooks.loss_for = distiller.wrap_loss(hooks.loss_for)
    if spec.get('vfm'):
        # The projector must be present for strict evaluation and resume as well as training.
        on_build(hooks, lambda model: distill.attach_projector(model, spec['vfm']))
        evaluate = hooks.evaluate

        def evaluate_after_gam(*args, **kwargs):
            distiller.epoch_end()
            return evaluate(*args, **kwargs)

        hooks.evaluate = evaluate_after_gam
    return distiller


def auxiliary_training(hooks, exp, distiller, deployment):
    import pa18

    def load_student(name, model):
        return pa18.load_student(model, common.resolve(exp['weights']), exp['weights_sha256'])

    hooks.load_coco_weights = load_student
    if not deployment:
        if distiller is None:
            raise ValueError('PA18 requires a distillation teacher')
        on_build(hooks, lambda model: pa18.attach(model, exp['pa18']))
        hooks.forward, hooks.loss_for = pa18.wrap_training(exp['pa18'], hooks.forward, hooks.loss_for)
        hooks.forward.pa18_teacher = lambda: distiller.teacher


def pruning(hooks, exp, deployment):
    import prune

    plan = hooks.paths.config_dir / 'prune_plan.json'

    def restore(model):
        if plan.exists():
            prune.apply(model, prune.load_plan(plan))
        elif deployment:
            raise FileNotFoundError(f'{plan} is missing: the pruned shapes of this run are unknown')
        return model

    on_build(hooks, restore)
    if not deployment:
        # Only a fresh start loads and prunes the EMA. Resume and deployment use the saved shapes.
        hooks.load_coco_weights = lambda name, model: prune.start(model, exp, plan)


def frozen_stem(hooks, freeze, copy_to_ema):
    import json

    def protect(model):
        print('FREEZE_STEM', json.dumps(freeze(model)), flush=True)
        return model

    on_build(hooks, protect)
    step = hooks.amp_step_with_ema

    def step_with_frozen_stem(optimizer, scaler, model, ema, updates, cfg):
        result = step(optimizer, scaler, model, ema, updates, cfg)
        copy_to_ema(model, ema)  # Avoid accumulating rounding error from EMA blends.
        return result

    hooks.amp_step_with_ema = step_with_frozen_stem


def explicit_qat(hooks):
    import qat

    def attach(model):
        qat.attach(model)
        return model

    on_build(hooks, attach)
