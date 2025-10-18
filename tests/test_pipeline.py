import pytest
from sklearn_pandas.pipeline import TransformerPipeline, _call_fit

# In py3, mock is included with the unittest standard library
# In py2, it's a separate package
try:
    from unittest.mock import patch
except ImportError:
    from mock import patch


class NoTransformT(object):
    """Transformer without transform method.
    """
    def fit(self, x):
        return self


class NoFitT(object):
    """Transformer without fit method.
    """
    def transform(self, x):
        return self


class Trans(object):
    """
    Transformer with fit and transform methods
    """
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        return self


def func_x_y(x, y, kwarg='kwarg'):
    """
    Function with required x and y arguments
    """
    return


def func_x(x, kwarg='kwarg'):
    """
    Function with required x argument
    """
    return


def func_raise_type_err(x, y, kwarg='kwarg'):
    """
    Function with required x and y arguments,
    raises TypeError
    """
    raise TypeError


def test_all_steps_fit_transform():
    """
    All steps must implement fit and transform. Otherwise, raise TypeError.
    """
    with pytest.raises(TypeError):
        TransformerPipeline([('svc', NoTransformT())])

    with pytest.raises(TypeError):
        TransformerPipeline([('svc', NoFitT())])


@patch.object(Trans, 'fit', side_effect=func_x_y)
def test_called_with_x_and_y(mock_fit):
    """
    Fit method with required X and y arguments is called with both and with
    any additional keywords
    """
    _call_fit(Trans().fit, 'X', 'y', kwarg='kwarg')
    mock_fit.assert_called_with('X', 'y', kwarg='kwarg')


@patch.object(Trans, 'fit', side_effect=func_x)
def test_called_with_x(mock_fit):
    """
    Fit method with a required X arguments is called with it and with
    any additional keywords
    """
    _call_fit(Trans().fit, 'X', 'y', kwarg='kwarg')
    mock_fit.assert_called_with('X', kwarg='kwarg')

    _call_fit(Trans().fit, 'X', kwarg='kwarg')
    mock_fit.assert_called_with('X', kwarg='kwarg')


@patch.object(Trans, 'fit', side_effect=func_raise_type_err)
def test_raises_type_error(mock_fit):
    """
    If a fit method with required X and y arguments raises a TypeError, it's
    re-raised (for a different reason) when it's called with one argument
    """
    with pytest.raises(TypeError):
        _call_fit(Trans().fit, 'X', 'y', kwarg='kwarg')


def test_transformer_pipeline_accepts_list():
    """
    Test that TransformerPipeline accepts list of steps.
    Regression test for issue #267 (tosequence removal in sklearn 1.7.0)
    """
    steps = [
        ('trans1', Trans()),
        ('trans2', Trans())
    ]

    pipeline = TransformerPipeline(steps)
    assert len(pipeline.steps) == 2
    assert pipeline.steps[0][0] == 'trans1'
    assert pipeline.steps[1][0] == 'trans2'
    assert isinstance(pipeline.steps, list)


def test_transformer_pipeline_accepts_tuple():
    """
    Test that TransformerPipeline accepts tuple of steps.
    Regression test for issue #267 (tosequence removal in sklearn 1.7.0)
    """
    steps = (
        ('trans1', Trans()),
        ('trans2', Trans())
    )

    pipeline = TransformerPipeline(steps)
    assert len(pipeline.steps) == 2
    assert pipeline.steps[0][0] == 'trans1'
    assert pipeline.steps[1][0] == 'trans2'
    assert isinstance(pipeline.steps, list)


def test_transformer_pipeline_accepts_generator():
    """
    Test that TransformerPipeline accepts generator of steps.
    Regression test for issue #267 (tosequence removal in sklearn 1.7.0)
    """

    def step_generator():
        yield ('trans1', Trans())
        yield ('trans2', Trans())

    pipeline = TransformerPipeline(step_generator())
    assert len(pipeline.steps) == 2
    assert pipeline.steps[0][0] == 'trans1'
    assert pipeline.steps[1][0] == 'trans2'
    assert isinstance(pipeline.steps, list)


def test_transformer_pipeline_steps_is_list():
    """
    Test that steps attribute is always a list after initialization.
    This ensures list() conversion works correctly (replacing tosequence).
    Regression test for issue #267 (tosequence removal in sklearn 1.7.0)
    """
    # Test with list input
    pipeline1 = TransformerPipeline([('trans', Trans())])
    assert isinstance(pipeline1.steps, list)

    # Test with tuple input
    pipeline2 = TransformerPipeline((('trans', Trans()),))
    assert isinstance(pipeline2.steps, list)

    # Test with iterator input
    pipeline3 = TransformerPipeline(iter([('trans', Trans())]))
    assert isinstance(pipeline3.steps, list)