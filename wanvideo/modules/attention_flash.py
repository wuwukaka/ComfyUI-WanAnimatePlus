import torch
from ...utils import log

def attention_func_error(*args, **kwargs):
    raise ImportError("Selected attention mode not available. Please ensure required packages are installed correctly.")

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except Exception as e:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except Exception as e:
    FLASH_ATTN_2_AVAILABLE = False


def _native_varlen(version):
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        return getattr(flash_attn_interface.flash_attn_varlen_func, "__module__", None) == "flash_attn_interface"
    return FLASH_ATTN_2_AVAILABLE and getattr(
        flash_attn.flash_attn_varlen_func, "__module__", None) == "flash_attn.flash_attn_interface"


def _cu_seqlens(lens, length, device):
    if lens is None:
        # One full sequence. Produce [0, length] only when the kernel needs it.
        return torch.arange(0, 2 * length, length, dtype=torch.int32, device=device)
    return torch.cat([lens.new_zeros([1]), lens]).cumsum(
        0, dtype=torch.int32).to(device, non_blocking=True)


if not FLASH_ATTN_2_AVAILABLE and not FLASH_ATTN_3_AVAILABLE:
    flash_attention = attention_func_error
else:
    def flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None, causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None):
        half_dtypes = (torch.float16, torch.bfloat16)

        # params
        b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype
        # Keep 2 * length within int32 for the single-sequence arange below.
        single = (
            not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled() and not torch.jit.is_tracing()
            and type(q) is type(k) is type(v) is torch.Tensor
            and (version is None or type(version) is int)
            and b == 1 and 0 < lq < 2**30 and 1 < lk < 2**30
            and q.is_cuda and q.device == k.device == v.device
            and q.ndim == k.ndim == 4 and k.size(0) == b and k.shape == v.shape
            and q.shape[2:] == k.shape[2:] and k.size(2) > 1 and k.size(3) > 0 and k.size(3) % 8 == 0
            and all(t.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and not t.requires_grad and t.layout == torch.strided and t.is_contiguous()
                    and t.storage_offset() == 0 and not t.is_neg() and t.data_ptr() % 16 == 0
                    for t in (q, k, v))
            and not torch.cuda.is_current_stream_capturing() and _native_varlen(version)
        )

        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)

        # preprocess query
        if q_lens is None:
            q = half(q.flatten(0, 1))
            if not single:
                q_lens = torch.tensor(
                    [lq] * b, dtype=torch.int32).to(
                        device=q.device, non_blocking=True)
        else:
            q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

        # preprocess key, value
        if k_lens is None:
            k = half(k.flatten(0, 1))
            v = half(v.flatten(0, 1))
            if not single:
                k_lens = torch.tensor(
                    [lk] * b, dtype=torch.int32).to(
                        device=k.device, non_blocking=True)
        elif (single and type(k_lens) is torch.Tensor and k_lens.device.type == "cpu"
              and k_lens.dtype in (torch.int32, torch.int64) and k_lens.layout == torch.strided
              and k_lens.shape == (1,) and k_lens.item() == lk
              and k.data_ptr() != v.data_ptr() and q.data_ptr() not in (k.data_ptr(), v.data_ptr())
              and k.untyped_storage().nbytes() == k.nbytes and v.untyped_storage().nbytes() == v.nbytes):
            # Full-length, read-only K/V already have the packed layout after dropping B.
            k = half(k[0])
            v = half(v[0])
            k_lens = None  # The checked singleton also has cumulative lengths [0, lk].
        else:
            k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
            v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

        q = q.to(v.dtype)
        k = k.to(v.dtype)

        if q_scale is not None:
            q = q * q_scale

        if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
            log.warning('Flash attention 3 is not available, use flash attention 2 instead.')

        if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
            # Note: dropout_p, window_size are not supported in FA3 now.
            x = flash_attn_interface.flash_attn_varlen_func(q=q, k=k, v=v,
                cu_seqlens_q=_cu_seqlens(q_lens, lq, q.device),
                cu_seqlens_k=_cu_seqlens(k_lens, lk, q.device),
                seqused_q=None, seqused_k=None, max_seqlen_q=lq, max_seqlen_k=lk,
                softmax_scale=softmax_scale, causal=causal,
                deterministic=deterministic).unflatten(0, (b, lq))
        else:
            assert FLASH_ATTN_2_AVAILABLE
            x = flash_attn.flash_attn_varlen_func(q=q, k=k, v=v,
                cu_seqlens_q=_cu_seqlens(q_lens, lq, q.device),
                cu_seqlens_k=_cu_seqlens(k_lens, lk, q.device),
                max_seqlen_q=lq, max_seqlen_k=lk, dropout_p=dropout_p,
                softmax_scale=softmax_scale, causal=causal, window_size=window_size,
                deterministic=deterministic).unflatten(0, (b, lq))
        return x.type(out_dtype)
