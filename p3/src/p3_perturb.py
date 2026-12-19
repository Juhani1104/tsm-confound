"""The three perturbations as each library makes them. No model, no resizing.

Every function takes a uint8 RGB stack (N, 32, 32, 3) and returns a stack of the same
shape: uint8 where the library returns uint8, float64 on the 0..255 scale where it
returns a float image (the name then ends in _f). Source references for every call are
in SOURCE_ANALYSIS.md.

What each library offers natively:
  Gaussian blur   Pillow ImageFilter.GaussianBlur, OpenCV GaussianBlur,
                  scikit-image filters.gaussian (a wrapper around scipy.ndimage)
  JPEG            Pillow and OpenCV each bundle their own libjpeg-turbo;
                  scikit-image has no codec: io.imsave goes through imageio to Pillow
  Gaussian noise  scikit-image util.random_noise is the only one-call function.
                  Pillow has Image.effect_noise (a grey noise image) and OpenCV has
                  randn (fills an array); adding the noise is left to the caller
"""

import ctypes
import io
import os
import tempfile
import warnings

import cv2
import numpy as np
import skimage.io
from PIL import Image, ImageChops, ImageFilter
from skimage.filters import gaussian
from skimage.util import img_as_float, img_as_ubyte, random_noise

LIBC = ctypes.CDLL(None)


def to_u8(f01):
    """A float image in 0..1 to uint8 with scikit-image's own img_as_ubyte.

    The clip only removes float overshoot of the order 1e-16 that img_as_ubyte would
    otherwise reject; it changes no rounded value.
    """
    return img_as_ubyte(np.clip(f01, 0.0, 1.0))


def rint_u8(f255):
    """Round half to even and clip: the float64 reference conversion."""
    return np.clip(np.rint(f255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Gaussian blur
def blur_pil(x, sigma):
    """ImageFilter.GaussianBlur(radius=sigma): three box-blur passes per axis."""
    return np.stack(
        [np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(sigma))) for im in x]
    )  # fmt: skip


def blur_cv2(x, sigma, ksize=(0, 0), border=cv2.BORDER_DEFAULT):
    """cv2.GaussianBlur. ksize (0, 0) lets OpenCV derive the size from sigma.

    Returns None when OpenCV rejects the arguments (sigma 0 with ksize (0, 0)).
    Works on uint8 (fixed-point kernel) and on float32 input alike.
    """
    try:
        return np.stack(
            [cv2.GaussianBlur(im, ksize, sigma, borderType=border) for im in x]
        )
    except cv2.error:
        return None  # fmt: skip


def blur_skimage_f(x, sigma, **kw):
    """skimage.filters.gaussian on the uint8 image; float64 output scaled to 0..255.

    With no keyword this is the default call: channel_axis=None, so the colour axis is
    filtered like a third spatial axis.
    """
    return np.stack([gaussian(im, sigma, **kw) for im in x]) * 255.0


def blur_ref_f(x, sigma, truncate=4.0):
    """Sampled Gaussian in float64, written out here as the common yardstick.

    Kernel exp(-k^2 / (2 sigma^2)) for |k| <= int(truncate * sigma + 0.5), normalised to
    sum 1; edges replicated; rows then columns; no rounding.
    """
    r = int(truncate * sigma + 0.5)
    if sigma <= 0 or r == 0:
        return x.astype(np.float64)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    y = x.astype(np.float64)
    for axis in (1, 2):
        pad = [(0, 0)] * 4
        pad[axis] = (r, r)
        p = np.pad(y, pad, mode="edge")
        n = y.shape[axis]
        y = sum(w * np.take(p, range(i, i + n), axis=axis) for i, w in enumerate(k))
    return y


def harmonized_ksize(sigma, truncate=4.0):
    """The odd kernel size with the same support as scipy's truncate rule."""
    return 2 * int(truncate * sigma + 0.5) + 1


# ------------------------------------------------------------------------ JPEG
def pil_encode(im, **kw):
    buf = io.BytesIO()
    Image.fromarray(im).save(buf, format="JPEG", **kw)
    return buf.getvalue()


def pil_decode(b):
    im = Image.open(io.BytesIO(b))
    assert im.mode == "RGB", im.mode
    return np.asarray(im)


def cv2_encode(im, params=(), rgb_to_bgr=True):
    """cv2.imencode. OpenCV reads the array as BGR, so RGB input is reversed first.

    rgb_to_bgr=False passes the RGB array as it is: the channel-order mistake.
    """
    src = np.ascontiguousarray(im[..., ::-1]) if rgb_to_bgr else im
    ok, enc = cv2.imencode(".jpg", src, list(params))
    assert ok
    return enc.tobytes()


def cv2_decode(b, bgr_to_rgb=True):
    out = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(out[..., ::-1]) if bgr_to_rgb else out


def skimage_roundtrip(im, tmpdir, **kw):
    """skimage.io.imsave then imread on a .jpg file; also returns the file's bytes.

    Keyword arguments (quality) are passed on to imageio and from there to Pillow.
    scikit-image 0.26 warns that passing them is deprecated; the warning is silenced
    here and recorded in SOURCE_ANALYSIS.md.
    """
    path = os.path.join(tmpdir, "a.jpg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skimage.io.imsave(path, im, check_contrast=False, **kw)
        out = skimage.io.imread(path)
    with open(path, "rb") as f:
        return out, f.read()


def jpeg_stack(x, enc, dec):
    """Encode and decode every image; returns the decoded stack and the byte strings."""
    bs = [enc(im) for im in x]
    return np.stack([dec(b) for b in bs]), bs


def jpeg_skimage_stack(x, **kw):
    with tempfile.TemporaryDirectory() as d:
        pairs = [skimage_roundtrip(im, d, **kw) for im in x]
    return np.stack([p[0] for p in pairs]), [p[1] for p in pairs]


def qtables(b):
    """Quantisation tables and chroma subsampling of a JPEG byte string, read by Pillow."""
    from PIL import JpegImagePlugin

    im = Image.open(io.BytesIO(b))
    q = {k: list(v) for k, v in im.quantization.items()}
    return q, JpegImagePlugin.get_sampling(im)


# -------------------------------------------------------------- Gaussian noise
# sigma is the standard deviation on the 0..1 scale; s255 = 255 * sigma.
def noise_skimage_f(x, sigma, seed, var=None):
    """random_noise(mode='gaussian', var=sigma**2): the parameter is a variance.

    One call on the whole stack, so one Generator(PCG64(seed)) stream covers all images.
    Returns the float64 output (clipped to 0..1 by the library) scaled to 0..255.
    """
    var = sigma**2 if var is None else var
    return random_noise(x, mode="gaussian", rng=seed, var=var) * 255.0


def noise_cv2(x, sigma, seed, u8_noise=False):
    """cv2.randn for the noise, cv2.add to add it with saturation to uint8.

    Default: noise in a float32 array, so cv2.add rounds the sum once.
    u8_noise=True: noise drawn straight into a uint8 array, a recipe often copied, in
    which randn itself rounds the noise and clips its negative half to 0.
    """
    n, flat = len(x), x.reshape(len(x) * 32, 96)
    cv2.setRNGSeed(seed)
    noise = np.empty(flat.shape, np.uint8 if u8_noise else np.float32)
    cv2.randn(noise, 0.0, 255.0 * sigma)
    if u8_noise:
        return cv2.add(flat, noise).reshape(n, 32, 32, 3)
    return cv2.add(flat, noise, dtype=cv2.CV_8U).reshape(n, 32, 32, 3)


def noise_pil(x, sigma, seed):
    """Image.effect_noise per channel, then ImageChops.add with offset -128.

    effect_noise returns a grey image floor(128 + s255 * z) clipped to 0..255, with z
    from libc rand(). Pillow has no seed argument; libc srand is called through ctypes
    so that the run can be repeated. That call is not part of Pillow. The value passed
    is 1000 + seed, because glibc treats srand(0) as srand(1): seeds 0 and 1 would
    otherwise give the same noise (the first full run showed exactly that).
    """
    LIBC.srand(1000 + seed)
    out = []
    for im in x:
        bands = [Image.effect_noise((32, 32), 255.0 * sigma) for _ in range(3)]
        noise = Image.merge("RGB", bands)
        out.append(np.asarray(ImageChops.add(Image.fromarray(im), noise, 1.0, -128)))
    return np.stack(out)


def draw_noise01(shape, sigma, seed):
    """The shared realization: the draw random_noise makes for the same seed and shape."""
    return np.random.default_rng(seed).normal(0.0, sigma, shape)


def same_ref(x, n01):
    """float64 sum on the 0..255 scale, one rounding (half to even), then clip."""
    return rint_u8(x.astype(np.float64) + 255.0 * n01)


def same_np_trunc(x, n01):
    """np.clip(...).astype(np.uint8): the cast drops the fraction instead of rounding."""
    return np.clip(x.astype(np.float64) + 255.0 * n01, 0, 255).astype(np.uint8)


def same_skimage(x, n01):
    """random_noise's own arithmetic on the given noise, then img_as_ubyte."""
    return to_u8(np.clip(img_as_float(x) + n01, 0.0, 1.0))


def same_cv2(x, n01):
    """cv2.add of the uint8 image and the noise as float32, saturated to uint8."""
    flat = x.reshape(len(x) * 32, 96)
    noise = (255.0 * n01).astype(np.float32).reshape(flat.shape)
    return cv2.add(flat, noise, dtype=cv2.CV_8U).reshape(x.shape)


def same_pil_chops(x, n01):
    """Noise rounded into a uint8 image centred on 128, then ImageChops.add(-128).

    The noise image can only hold -128..127, so larger draws are cut before the sum.
    """
    noise = rint_u8(128.0 + 255.0 * n01)
    return np.stack([
        np.asarray(ImageChops.add(Image.fromarray(a), Image.fromarray(b), 1.0, -128))
        for a, b in zip(x, noise)
    ])  # fmt: skip


def same_pil_f2l(x, n01):
    """The float sum held in Pillow mode F and converted to mode L band by band.

    Pillow's F-to-L conversion clips and then drops the fraction.
    """
    s = (x.astype(np.float64) + 255.0 * n01).astype(np.float32)
    out = np.empty(x.shape, np.uint8)
    for i in range(len(x)):
        for c in range(3):
            band = Image.fromarray(np.ascontiguousarray(s[i, :, :, c]))
            assert band.mode == "F"
            out[i, :, :, c] = np.asarray(band.convert("L"))
    return out
