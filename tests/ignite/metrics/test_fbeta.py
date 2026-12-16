import os

import numpy as np
import pytest
import torch
from sklearn.metrics import fbeta_score

import ignite.distributed as idist
from ignite.engine import Engine
from ignite.metrics import Fbeta, Precision, Recall

torch.manual_seed(12)


def test_wrong_inputs():
    with pytest.raises(ValueError, match=r"Beta should be a positive integer"):
        Fbeta(0.0)

    with pytest.raises(ValueError, match=r"Input precision metric should have average=False"):
        p = Precision(average="micro")
        Fbeta(1.0, precision=p)

    with pytest.raises(ValueError, match=r"Input recall metric should have average=False"):
        r = Recall(average="samples")
        Fbeta(1.0, recall=r)

    with pytest.raises(ValueError, match=r"If precision argument is provided, device should be None"):
        p = Precision(average=False)
        Fbeta(1.0, precision=p, device="cpu")

    with pytest.raises(ValueError, match=r"If precision argument is provided, output_transform should be None"):
        p = Precision(average=False)
        Fbeta(1.0, precision=p, output_transform=lambda x: x)

    with pytest.raises(ValueError, match=r"If recall argument is provided, device should be None"):
        r = Recall(average=False)
        Fbeta(1.0, recall=r, device="cpu")

    with pytest.raises(ValueError, match=r"If recall argument is provided, output_transform should be None"):
        r = Recall(average=False)
        Fbeta(1.0, recall=r, output_transform=lambda x: x)

    # class_names validation
    with pytest.raises(ValueError, match="class_names must be a list of strings"):
        Fbeta(beta=1.0, average=False, class_names=[1, 2])

    with pytest.raises(ValueError, match="class_names is only applicable when average=False or average=None"):
        Fbeta(beta=1.0, average=True, class_names=["cat", "dog"])

    p_no_cn = Precision(average=False)
    with pytest.raises(ValueError, match="precision and recall metric class_names must match Fbeta class_names"):
        Fbeta(beta=1.0, average=False, class_names=["cat", "dog"], precision=p_no_cn)

    r_no_cn = Recall(average=False)
    with pytest.raises(ValueError, match="precision and recall metric class_names must match Fbeta class_names"):
        Fbeta(beta=1.0, average=False, class_names=["cat", "dog"], recall=r_no_cn)

    p = Precision(average=False, class_names=["cat", "dog"])
    r = Recall(average=False, class_names=["a", "b"])
    with pytest.raises(ValueError, match="precision and recall class_names must match"):
        Fbeta(beta=1.0, average=False, precision=p, recall=r)


def _output_transform(output):
    return output["y_pred"], output["y"]


@pytest.mark.parametrize(
    "precision_cls, recall_cls, average, output_transform",
    [
        (None, None, False, None),
        (None, None, True, None),
        (None, None, False, _output_transform),
        (None, None, True, _output_transform),
        (
            lambda device: Precision(average=False, device=device),
            lambda device: Recall(average=False, device=device),
            False,
            None,
        ),
        (
            lambda device: Precision(average=False, device=device),
            lambda device: Recall(average=False, device=device),
            True,
            None,
        ),
    ],
)
def test_integration(precision_cls, recall_cls, average, output_transform, available_device):
    if precision_cls is None:
        p = None
    else:
        p = precision_cls(available_device)
        assert p._device == torch.device(available_device)
    if recall_cls is None:
        r = None
    else:
        r = recall_cls(available_device)
        assert r._device == torch.device(available_device)

    n_iters = 10
    batch_size = 10
    n_classes = 10

    y_true = torch.arange(n_iters * batch_size, dtype=torch.long, device=available_device) % n_classes
    y_pred = 0.2 * torch.rand(n_iters * batch_size, n_classes, device=available_device)
    for i in range(n_iters * batch_size):
        if torch.rand(1) > 0.4:
            y_pred[i, y_true[i]] = 1.0
        else:
            j = torch.randint(0, n_classes, size=(1,))
            y_pred[i, j] = 0.7

    y_true_batch_values = iter(y_true.reshape(n_iters, batch_size))
    y_pred_batch_values = iter(y_pred.reshape(n_iters, batch_size, n_classes))

    def update_fn(engine, batch):
        y_true_batch = next(y_true_batch_values)
        y_pred_batch = next(y_pred_batch_values)
        if output_transform is not None:
            return {"y_pred": y_pred_batch, "y": y_true_batch}
        return y_pred_batch, y_true_batch

    evaluator = Engine(update_fn)

    device = None if p is not None and r is not None else available_device
    f2 = Fbeta(beta=2.0, average=average, precision=p, recall=r, output_transform=output_transform, device=device)

    f2.attach(evaluator, "f2")

    data = list(range(n_iters))
    state = evaluator.run(data, max_epochs=1)

    y_true_np = y_true.cpu().numpy()
    y_pred_np = torch.argmax(y_pred, dim=-1).cpu().numpy()
    f2_true = fbeta_score(y_true_np, y_pred_np, average="macro" if average else None, beta=2.0)

    assert f2_true == pytest.approx(state.metrics["f2"])


def _test_distrib_integration(device):
    rank = idist.get_rank()

    def _test(p, r, average, n_epochs, metric_device):
        n_iters = 60
        batch_size = 16
        n_classes = 7

        torch.manual_seed(12 + rank)

        y_true = torch.randint(0, n_classes, size=(n_iters * batch_size,)).to(device)
        y_preds = torch.rand(n_iters * batch_size, n_classes).to(device)

        def update(engine, i):
            return (
                y_preds[i * batch_size : (i + 1) * batch_size, :],
                y_true[i * batch_size : (i + 1) * batch_size],
            )

        engine = Engine(update)

        fbeta = Fbeta(beta=2.5, average=average, device=metric_device)
        fbeta.attach(engine, "f2.5")

        data = list(range(n_iters))
        engine.run(data=data, max_epochs=n_epochs)

        y_preds = idist.all_gather(y_preds)
        y_true = idist.all_gather(y_true)

        assert "f2.5" in engine.state.metrics
        res = engine.state.metrics["f2.5"]
        if isinstance(res, torch.Tensor):
            res = res.cpu().numpy()

        true_res = fbeta_score(
            y_true.cpu().numpy(),
            torch.argmax(y_preds, dim=1).cpu().numpy(),
            beta=2.5,
            average="macro" if average else None,
        )

        assert pytest.approx(res) == true_res

    metric_devices = ["cpu"]
    if device.type != "xla":
        metric_devices.append(idist.device())
    for metric_device in metric_devices:
        _test(None, None, average=True, n_epochs=1, metric_device=metric_device)
        _test(None, None, average=True, n_epochs=2, metric_device=metric_device)
        precision = Precision(average=False, device=metric_device)
        recall = Recall(average=False, device=metric_device)
        _test(precision, recall, average=False, n_epochs=1, metric_device=metric_device)
        _test(precision, recall, average=False, n_epochs=2, metric_device=metric_device)


@pytest.mark.distributed
@pytest.mark.skipif(not idist.has_native_dist_support, reason="Skip if no native dist support")
@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="Skip if no GPU")
def test_distrib_nccl_gpu(distributed_context_single_node_nccl):
    device = idist.device()
    _test_distrib_integration(device)


@pytest.mark.distributed
@pytest.mark.skipif(not idist.has_native_dist_support, reason="Skip if no native dist support")
def test_distrib_gloo_cpu_or_gpu(distributed_context_single_node_gloo):
    device = idist.device()
    _test_distrib_integration(device)


@pytest.mark.distributed
@pytest.mark.skipif(not idist.has_hvd_support, reason="Skip if no Horovod dist support")
@pytest.mark.skipif("WORLD_SIZE" in os.environ, reason="Skip if launched as multiproc")
def test_distrib_hvd(gloo_hvd_executor):
    device = torch.device("cpu" if not torch.cuda.is_available() else "cuda")
    nproc = 4 if not torch.cuda.is_available() else torch.cuda.device_count()

    gloo_hvd_executor(_test_distrib_integration, (device,), np=nproc, do_init=True)


@pytest.mark.tpu
@pytest.mark.skipif("NUM_TPU_WORKERS" in os.environ, reason="Skip if NUM_TPU_WORKERS is in env vars")
@pytest.mark.skipif(not idist.has_xla_support, reason="Skip if no PyTorch XLA package")
def test_distrib_single_device_xla():
    device = idist.device()
    _test_distrib_integration(device)


def _test_distrib_xla_nprocs(index):
    device = idist.device()
    _test_distrib_integration(device)


@pytest.mark.tpu
@pytest.mark.skipif("NUM_TPU_WORKERS" not in os.environ, reason="Skip if no NUM_TPU_WORKERS in env vars")
@pytest.mark.skipif(not idist.has_xla_support, reason="Skip if no PyTorch XLA package")
def test_distrib_xla_nprocs(xmp_executor):
    n = int(os.environ["NUM_TPU_WORKERS"])
    xmp_executor(_test_distrib_xla_nprocs, args=(), nprocs=n)


@pytest.mark.multinode_distributed
@pytest.mark.skipif(not idist.has_native_dist_support, reason="Skip if no native dist support")
@pytest.mark.skipif("MULTINODE_DISTRIB" not in os.environ, reason="Skip if not multi-node distributed")
def test_multinode_distrib_gloo_cpu_or_gpu(distributed_context_multi_node_gloo):
    device = idist.device()
    _test_distrib_integration(device)


@pytest.mark.multinode_distributed
@pytest.mark.skipif(not idist.has_native_dist_support, reason="Skip if no native dist support")
@pytest.mark.skipif("GPU_MULTINODE_DISTRIB" not in os.environ, reason="Skip if not multi-node distributed")
def test_multinode_distrib_nccl_gpu(distributed_context_multi_node_nccl):
    device = idist.device()
    _test_distrib_integration(device)


@pytest.mark.parametrize(
    "precision_cls, recall_cls, class_names",
    [
        (None, None, ["cat", "dog", "bird"]),
        (
            lambda device: Precision(average=False, device=device, class_names=["cat", "dog", "bird"]),
            lambda device: Recall(average=False, device=device, class_names=["cat", "dog", "bird"]),
            None,
        ),
    ],
)
def test_class_names_integration(precision_cls, recall_cls, class_names, available_device):
    p = precision_cls(available_device) if precision_cls else None
    r = recall_cls(available_device) if recall_cls else None

    y_true = torch.tensor([0, 1, 2])
    y_pred = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    device = None if p is not None and r is not None else available_device
    f1 = Fbeta(beta=1.0, average=False, precision=p, recall=r, class_names=class_names, device=device)
    f1.update((y_pred, y_true))
    res = f1.compute()
    assert isinstance(res, dict)
    assert list(res.keys()) == ["cat", "dog", "bird"]
    assert res == {"cat": 1.0, "dog": 1.0, "bird": 1.0}


def test_wrong_average_and_is_multilabel_inputs():
    # 'weighted' and 'samples' can not be composed from per-class precision and recall
    for average in ["weighted", "samples", "wrong"]:
        with pytest.raises(ValueError, match=r"Argument average should be None or a boolean or one of values"):
            Fbeta(1.0, average=average)

        with pytest.raises(ValueError, match=r"Argument average should be None or a boolean or one of values"):
            Fbeta(1.0, average=average, precision=Precision(average=average), recall=Recall(average=average))

    with pytest.raises(ValueError, match=r"Input precision metric should have is_multilabel=False"):
        Fbeta(1.0, average=False, precision=Precision(average=False, is_multilabel=True))

    with pytest.raises(ValueError, match=r"Input recall metric should have is_multilabel=False"):
        Fbeta(1.0, average=False, recall=Recall(average=False, is_multilabel=True))

    with pytest.raises(ValueError, match=r"Input precision metric should have is_multilabel=True"):
        Fbeta(1.0, average=False, is_multilabel=True, precision=Precision(average=False))

    with pytest.raises(ValueError, match=r"Input recall metric should have is_multilabel=True"):
        Fbeta(1.0, average=False, is_multilabel=True, recall=Recall(average=False))

    with pytest.raises(ValueError, match=r"Input precision metric should have is_multilabel=True"):
        Fbeta(
            1.0,
            average=True,
            is_multilabel=True,
            precision=Precision(average=False),
            recall=Recall(average=False, is_multilabel=True),
        )


# Fbeta average -> average of the precision and recall metrics it needs
_SUB_AVERAGE = {False: False, True: False, None: None, "macro": None, "micro": "micro"}


@pytest.mark.parametrize("average", [False, True, None, "macro", "micro"])
@pytest.mark.parametrize("sub_average", [False, True, None, "macro", "micro", "weighted", "samples"])
@pytest.mark.parametrize("which", ["precision", "recall", "both"])
def test_wrong_sub_metric_average(average, sub_average, which):
    expected = _SUB_AVERAGE[average]
    stored = "macro" if sub_average is True else sub_average
    if stored == expected:
        pytest.skip("precision and recall averages are consistent with Fbeta average")

    kwargs = {}
    if which in ("precision", "both"):
        kwargs["precision"] = Precision(average=sub_average)
    if which in ("recall", "both"):
        kwargs["recall"] = Recall(average=sub_average)

    with pytest.raises(ValueError, match=r"Input (precision|recall) metric should have average="):
        Fbeta(1.0, average=average, **kwargs)


def _make_data(kind, device):
    torch.manual_seed(12)
    n_samples, n_classes = 60, 5

    if kind == "binary":
        y = torch.randint(0, 2, size=(n_samples,))
        y_pred = torch.randint(0, 2, size=(n_samples,))
        y_np, y_pred_np = y.numpy(), y_pred.numpy()
    elif kind == "multiclass":
        y = torch.randint(0, n_classes, size=(n_samples,))
        y_pred = torch.rand(n_samples, n_classes)
        # the last class is never predicted, so that its precision is 0 / 0 -> 0
        y_pred[:, -1] -= 2.0
        y_np, y_pred_np = y.numpy(), torch.argmax(y_pred, dim=1).numpy()
    else:
        y = torch.randint(0, 2, size=(n_samples, n_classes))
        y_pred = torch.randint(0, 2, size=(n_samples, n_classes))
        # the first label is never predicted, so that its precision is 0 / 0 -> 0
        y_pred[:, 0] = 0
        y_np, y_pred_np = y.numpy(), y_pred.numpy()

    return y_pred.to(device), y.to(device), y_pred_np, y_np


def _sklearn_average(kind, average):
    if kind == "binary" and isinstance(average, bool):
        # Fbeta with average=True or False returns the score of the positive class for binary data
        return "binary"
    if average is True:
        return "macro"
    if average is False:
        return None
    return average


@pytest.mark.parametrize("kind", ["binary", "multiclass", "multilabel"])
@pytest.mark.parametrize("average", [False, True, None, "macro", "micro"])
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("pre_instantiated", [False, True])
def test_against_sklearn(kind, average, beta, pre_instantiated, available_device):
    y_pred, y, y_pred_np, y_np = _make_data(kind, available_device)
    is_multilabel = kind == "multilabel"

    kwargs = {"beta": beta, "average": average, "is_multilabel": is_multilabel}
    if pre_instantiated:
        sub_average = _SUB_AVERAGE[average]
        kwargs["precision"] = Precision(average=sub_average, is_multilabel=is_multilabel, device=available_device)
        kwargs["recall"] = Recall(average=sub_average, is_multilabel=is_multilabel, device=available_device)
    else:
        kwargs["device"] = available_device
    metric = Fbeta(**kwargs)

    batch_size = 10
    n_iters = y.shape[0] // batch_size

    def update_fn(engine, i):
        s = slice(i * batch_size, (i + 1) * batch_size)
        return y_pred[s], y[s]

    evaluator = Engine(update_fn)
    metric.attach(evaluator, "fbeta")
    state = evaluator.run(list(range(n_iters)), max_epochs=1)

    sk_average = _sklearn_average(kind, average)
    sk_kwargs = {}
    if kind == "multiclass":
        sk_kwargs["labels"] = list(range(y_pred.shape[1]))
    elif kind == "binary" and sk_average != "binary":
        sk_kwargs["labels"] = [0, 1]
    expected = fbeta_score(y_np, y_pred_np, beta=beta, average=sk_average, zero_division=0, **sk_kwargs)

    res = torch.as_tensor(state.metrics["fbeta"]).cpu().numpy()
    assert res.shape == np.asarray(expected).shape
    np.testing.assert_allclose(res, expected, rtol=1e-5, atol=1e-6)
