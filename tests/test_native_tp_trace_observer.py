"""Logical residual traces must not change deferred collective execution."""
import torch
import pytest
from util.validate_native_tp import digest, finish_pending_trace, record_trace


def test_deferred_trace_observes_completed_residual_without_mutation():
    context = {'ir_trace': []}
    x = torch.tensor([1., 2.])
    pending = torch.tensor([3., 4.])
    params = {'resid_pending': pending, 'resid_pending_ar': True}
    record_trace(context, 'block0', x, params)
    assert context['ir_trace'] == []
    with pytest.raises(AssertionError, match='before deferred residual'):
        finish_pending_trace(context, params)
    assert torch.equal(x, torch.tensor([1., 2.]))
    assert params['resid_pending'] is pending
    # Model execution, rather than the observer, completes the collective/add.
    x.add_(params.pop('resid_pending'))
    params.pop('resid_pending_ar')
    expected = x.clone()
    finish_pending_trace(context, params)
    assert torch.equal(x, expected)
    assert context['ir_trace'] == [('block0', [2], digest(expected))]
    finish_pending_trace(context, params)
    assert len(context['ir_trace']) == 1
    record_trace(context, 'block1', x, {})
    assert [row[0] for row in context['ir_trace']] == ['block0', 'block1']


def test_pending_trace_cannot_be_overwritten():
    context = {'ir_trace': []}
    x = torch.ones(2)
    record_trace(context, 'block0', x, {'resid_pending': x})
    with pytest.raises(AssertionError, match='not settled'):
        record_trace(context, 'block1', x, {})
