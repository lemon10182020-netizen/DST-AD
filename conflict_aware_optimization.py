"""
Shared-only conflict-aware optimization skeleton.

This file describes the optimizer-level idea without exposing the full training
implementation.
"""


def shared_only_conflict_aware_step(model, optimizer, temporal_loss, spatial_loss):
    """
    Apply conflict mitigation only to shared parameters.

    Parameter groups:
        theta_temp: temporal-stream private parameters
        theta_spat: spatial-stream private parameters
        theta_shared: shared memory/message/time parameters
        theta_other: remaining trainable parameters
    """
    groups = model.parameter_groups()

    # 1. Compute branch-specific gradients.
    grad_temp = gradient(temporal_loss, groups.theta_shared)
    grad_spat = gradient(spatial_loss, groups.theta_shared)

    # 2. Detect gradient conflict on shared parameters.
    if dot(grad_temp, grad_spat) < 0:
        grad_temp, grad_spat = pcgrad_projection(grad_temp, grad_spat)

    # 3. Optionally rebalance the two projected gradients asymmetrically.
    grad_temp, grad_spat = asymmetric_balance(
        grad_temp,
        grad_spat,
        keep_spatial_dominant=True,
    )

    # 4. Assign gradients.
    assign_gradient(groups.theta_temp, gradient(temporal_loss, groups.theta_temp))
    assign_gradient(groups.theta_spat, gradient(spatial_loss, groups.theta_spat))
    assign_gradient(groups.theta_shared, grad_temp + grad_spat)
    assign_gradient(groups.theta_other, gradient(temporal_loss + spatial_loss, groups.theta_other))

    optimizer.step()


def pcgrad_projection(grad_temp, grad_spat):
    """
    Remove conflicting components from two gradients.

    Algorithmic form:
        grad_temp_proj = grad_temp - dot(grad_temp, grad_spat) / norm(grad_spat)^2 * grad_spat
        grad_spat_proj = grad_spat - dot(grad_temp, grad_spat) / norm(grad_temp)^2 * grad_temp
    """
    grad_temp_proj = remove_component(grad_temp, direction=grad_spat)
    grad_spat_proj = remove_component(grad_spat, direction=grad_temp)
    return grad_temp_proj, grad_spat_proj


def asymmetric_balance(grad_temp, grad_spat, keep_spatial_dominant=True):
    """
    Rebalance gradient magnitudes without forcing equality.

    The spatial stream is allowed to remain the stronger structural signal,
    while the temporal stream is prevented from being completely suppressed.
    """
    temp_norm = norm(grad_temp)
    spat_norm = norm(grad_spat)

    target_temp_norm, target_spat_norm = asymmetric_targets(
        temp_norm,
        spat_norm,
        keep_spatial_dominant=keep_spatial_dominant,
    )

    grad_temp = scale_towards(grad_temp, target_temp_norm)
    grad_spat = scale_towards(grad_spat, target_spat_norm)

    return grad_temp, grad_spat


def gradient(loss, params):
    raise NotImplementedError


def dot(a, b):
    raise NotImplementedError


def norm(g):
    raise NotImplementedError


def remove_component(gradient_value, direction):
    raise NotImplementedError


def asymmetric_targets(temp_norm, spat_norm, keep_spatial_dominant=True):
    raise NotImplementedError


def scale_towards(gradient_value, target_norm):
    raise NotImplementedError


def assign_gradient(params, grads):
    raise NotImplementedError
