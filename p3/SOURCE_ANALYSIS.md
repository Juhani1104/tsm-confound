# P3 source analysis: what each library actually runs

**Question:** For Gaussian blur, JPEG compression and Gaussian noise, which code does each of Pillow, OpenCV and scikit-image run, with which defaults, and which of them share an implementation?

Every statement below points at the source of the exact version that was installed and run. Line numbers are for these tags:

| Package | Version run | Source tag (commit) |
|---|---|---|
| Pillow | 13.0.0 | [`13.0.0`](https://github.com/python-pillow/Pillow/tree/13.0.0) (`293218a`) |
| OpenCV (`opencv-python-headless` 5.1.0.95) | 5.1.0 | [`5.1.0`](https://github.com/opencv/opencv/tree/5.1.0) (`e4f78fb`) |
| scikit-image | 0.26.0 | [`v0.26.0`](https://github.com/scikit-image/scikit-image/tree/v0.26.0) (`ee0a7a3`) |
| SciPy (under scikit-image) | 1.18.1 | [`v1.18.1`](https://github.com/scipy/scipy/tree/v1.18.1) (`e4e854e`) |
| imageio (under scikit-image) | 2.38.2 | [`v2.38.2`](https://github.com/imageio/imageio/tree/v2.38.2) (`7f76ac4`) |
| libjpeg-turbo inside the Pillow wheel | 3.2.0 | [`3.2.0`](https://github.com/libjpeg-turbo/libjpeg-turbo/tree/3.2.0) (`c85e6b9`) |
| libjpeg-turbo inside the OpenCV wheel | 3.1.2 | OpenCV's own copy in [`3rdparty/libjpeg-turbo`](https://github.com/opencv/opencv/tree/5.1.0/3rdparty/libjpeg-turbo) |

The two libjpeg-turbo versions come from the running libraries themselves (`PIL.features.version("libjpeg_turbo")` and `cv2.getBuildInformation()`, saved in `results/env.json` and `results/cv2_build_info.txt`).

Three labels are used. **Read**: taken from the source lines cited. **Measured**: confirmed by running the installed wheel (`results/checks.json`, `results/audit.txt`). **Unknown**: not established; nothing is assumed.

How far the cited source is the code that ran:

- **Python files: identical.** The 13 installed `.py` files cited below (Pillow, scikit-image, SciPy, imageio) are byte-for-byte the files at the tags in the table.
- **Compiled code: version match plus behaviour.** Wheels ship binaries, so the C and C++ sources cannot be compared directly. The binaries report the versions in the table; OpenCV's error message for sigma 0 names `smooth.dispatch.cpp:292`, the line of the assertion at the tag; and two Pillow C paths (`BoxBlur.c`, `Effects.c`) were rewritten from the cited lines and reproduce the installed library's output bit for bit. Whether the wheel builders applied patches elsewhere is **unknown**.
- Every line range cited was checked against a checkout of the tag.

## Who shares what

| Perturbation | Pillow | OpenCV | scikit-image |
|---|---|---|---|
| Gaussian blur | own C code: three box blurs per axis | own C++ code: sampled Gaussian, fixed point for uint8 | no filter of its own: calls `scipy.ndimage.gaussian_filter` |
| JPEG | libjpeg-turbo 3.2.0, bundled | libjpeg-turbo 3.1.2, bundled | **no codec**: `io.imsave` → imageio → Pillow |
| Gaussian noise | **no add-noise function**; `Image.effect_noise` makes a grey noise image | **no add-noise function**; `cv2.randn` fills an array | `util.random_noise`, built on NumPy's `Generator` |

So there are three blur implementations, one JPEG algorithm in two builds (scikit-image's JPEG is Pillow's and must not be counted as a third), and one native noise function. For Pillow and OpenCV, "Gaussian noise" is a recipe the user writes, and the recipe decides the result.

## 1. Gaussian blur

### Pillow: `ImageFilter.GaussianBlur(radius)`

- **API.** `radius` is documented as the standard deviation, default 2. If it is 0 the filter returns a copy without calling C ([`ImageFilter.py` L182–202](https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/ImageFilter.py#L182-L202)). The C entry point fixes `passes = 3` ([`_imaging.c` L1273–1295](https://github.com/python-pillow/Pillow/blob/13.0.0/src/_imaging.c#L1273-L1295)).
- **Algorithm (read).** Not a sampled Gaussian. `ImagingGaussianBlur` turns sigma into a fractional box radius and runs `ImagingBoxBlur` with 3 passes along x, then 3 along y ([`BoxBlur.c` L305–333](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L305-L333), [L272–295](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L272-L295)). The radius follows Gwosdek et al. (2011): `L = sqrt(12·sigma²/3 + 1)`, integer part `l = floor((L−1)/2)`, plus a fractional weight for the two outermost pixels.
- **Precision (read).** Weights are 24-bit fixed point (`ww`, `fw`, [L174–176](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L174-L176)). Every pass writes uint8 with round-half-up, `(bulk + (1 << 23)) >> 24` ([L31–35](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L31-L35)). The image is therefore rounded six times, not once.
- **Border (read).** The first and last pixel are repeated outwards ([L37–55](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L37-L55)). There is no border option.
- **Kernel size, truncation.** Not applicable: the support is the box length, about `sqrt(4·sigma² + 1)` pixels per pass. No parameter.
- **dtype, channels (read).** uint8 modes only; bands are filtered independently ([L257–266](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/BoxBlur.c#L257-L266)). Output is uint8.
- **Near zero.** For 0 < sigma the filter always runs. With sigma 0.2, `l = 0` and the fractional radius is 0.00676, so `ww` = 16553519 and `fw` = 111848 out of 2²⁴: each pass gives each neighbour a weight of 0.67%. That keeps the kernel's variance at sigma², where a Gaussian sampled at the pixel centres gives each neighbour 0.0004%. **Measured:** this arithmetic, rewritten in `src/p3_audit.py`, reproduces Pillow's output bit for bit on all 1000 images at sigma 0.01 to 0.2; a single white pixel comes out as 237 with 6 in each neighbour (2.4%).

### OpenCV: `cv2.GaussianBlur(src, ksize, sigmaX)`

- **API (read).** `sigmaY = 0` (then equal to `sigmaX`), `borderType = BORDER_DEFAULT`, `hint = ALGO_HINT_DEFAULT` ([`imgproc.hpp` L1307–1310](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/include/opencv2/imgproc.hpp#L1307-L1310)). `BORDER_DEFAULT` is `BORDER_REFLECT_101`, `gfedcb|abcdefgh|gfedcba` ([`base.hpp` L268–275](https://github.com/opencv/opencv/blob/5.1.0/modules/core/include/opencv2/core/base.hpp#L268-L275)).
- **Kernel size (read).** With `ksize = (0, 0)` the size comes from sigma and from the dtype: `cvRound(sigma·3·2 + 1) | 1` for uint8, `cvRound(sigma·4·2 + 1) | 1` for every other depth ([`smooth.dispatch.cpp` L286–290](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L286-L290)). So uint8 input is cut at 3 sigma and float input at 4 sigma.
- **sigma = 0 (read and measured).** With `ksize = (0, 0)` and sigma 0 the size stays 0 and the assertion on [L292](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L292-L293) fails: the call raises `cv2.error`. With an explicit `ksize`, sigma ≤ 0 does not mean "no blur": it is replaced by `0.3·((ksize−1)·0.5 − 1) + 0.8`, or by fixed binomial kernels for sizes 1 to 9 ([L85–150](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L85-L150)). A 1×1 kernel copies the input ([L550–554](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L550-L554)).
- **Algorithm (read).** A sampled Gaussian `exp(−x²/(2·sigma²))`, normalised to sum 1 in software floating point ([L146–195](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L146-L195)), applied as a separable filter.
- **Precision (read).** For uint8 input the kernel is converted to `ufixedpoint16`, which keeps 8 fractional bits ([`fixedpoint.inl.hpp` L326–333](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/fixedpoint.inl.hpp#L326-L333)); the rounding error of each tap is carried to the next so the taps still sum to 256 ([`smooth.dispatch.cpp` L222–257](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L222-L257)). The filter then runs in fixed point, `GaussianBlurFixedPoint` ([L575–639](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L575-L639)). Other depths go to `sepFilter2D` with a float kernel ([L718–735](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L718-L735)).
- **Alternative code paths.** The source has an Intel IPP path, compiled only with `OPENCV_IPP_GAUSSIAN_BLUR` ([`imgproc/CMakeLists.txt` L24–25](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/CMakeLists.txt#L24-L25), [`smooth.dispatch.cpp` L388](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L388)), and a HAL path taken for uint8 only under `ALGO_HINT_APPROX` ([L618–633](https://github.com/opencv/opencv/blob/5.1.0/modules/imgproc/src/smooth.dispatch.cpp#L618-L633)); the default hint is `ALGO_HINT_ACCURATE` unless the build says otherwise ([`system.cpp` L2824–2831](https://github.com/opencv/opencv/blob/5.1.0/modules/core/src/system.cpp#L2824-L2831)). The installed wheel is built with IPP 2026.1.0. **Measured:** switching IPP off (`cv2.ipp.setUseIPP(False)`) changes no output value, for uint8 or float32, and `ALGO_HINT_APPROX` gives the same output as the default. **Unknown:** whether the wheel was compiled with `OPENCV_IPP_GAUSSIAN_BLUR`; the measurement only shows that no path with different results was taken on these inputs.
- **dtype, channels.** Output has the input's dtype. Channels are filtered independently, so BGR versus RGB order does not matter for blur.

### scikit-image: `skimage.filters.gaussian(image, sigma)`

- **API (read).** Defaults: `sigma=1.0`, `mode='nearest'`, `truncate=4.0`, `preserve_range=False`, `channel_axis=None` ([`_shared/filters.py` L19–29](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/_shared/filters.py#L19-L29)).
- **It is SciPy (read).** The function converts the image to float and returns `scipy.ndimage.gaussian_filter(...)` ([L129–136](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/_shared/filters.py#L129-L136)). scikit-image contains no Gaussian filter of its own.
- **Channels (read and measured).** Only when `channel_axis` is given is a sigma of 0 inserted for the colour axis ([L122–128](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/_shared/filters.py#L122-L128)). With the default `None`, a 32×32×3 array is filtered along all three axes: red, green and blue are blurred into each other, with replicated ends. No warning is raised.
- **Algorithm (read).** SciPy samples `exp(−0.5·x²/sigma²)` and divides by the sum ([`_filters.py` L656–666](https://github.com/scipy/scipy/blob/v1.18.1/scipy/ndimage/_filters.py#L656-L666)); the radius is `int(truncate·sigma + 0.5)` ([L747](https://github.com/scipy/scipy/blob/v1.18.1/scipy/ndimage/_filters.py#L747)); axes with sigma ≤ 1e-15 are skipped ([L853](https://github.com/scipy/scipy/blob/v1.18.1/scipy/ndimage/_filters.py#L853)). SciPy's own default border is `reflect`; scikit-image overrides it with `nearest`, which repeats the edge pixel.
- **dtype (read and measured).** uint8 input is scaled by 1/255 to float64 ([`dtype.py` L346–352](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/dtype.py#L346-L352)) and the result is returned as **float64 in 0..1, never rounded**. Getting uint8 back is the caller's step; `img_as_ubyte` multiplies by 255, rounds half to even (`np.rint`) and clips ([L308–330](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/dtype.py#L308-L330)).

### Blur side by side

| | Pillow | OpenCV (uint8) | scikit-image |
|---|---|---|---|
| Kernel | 3 box blurs per axis | sampled Gaussian | sampled Gaussian (SciPy) |
| Support | box length ≈ `sqrt(4σ²+1)` per pass | `round(6σ+1)\|1` taps (3σ); 4σ for float input | `2·int(4σ+0.5)+1` taps (4σ) |
| Border | repeat edge, fixed | reflect-101, selectable | repeat edge (`nearest`), selectable |
| Arithmetic | 24-bit fixed point, rounded to uint8 after each of 6 passes | kernel in 8 fractional bits, fixed point | float64 |
| Output | uint8 | input dtype | float64 in 0..1 |
| sigma = 0 | returns a copy | raises with `ksize=(0,0)` | identity |
| Colour axis | per band | per channel | **filtered across channels by default** |

## 2. JPEG

### Pillow: `Image.save(format="JPEG")`

- **Defaults (read).** `quality` and `subsampling` default to −1, meaning "leave libjpeg's default"; `optimize` and `progressive` default to False ([`JpegImagePlugin.py` L690–691](https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/JpegImagePlugin.py#L690-L691), [L816–818](https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/JpegImagePlugin.py#L816-L818); C side [`encode.c` L1312–1319](https://github.com/python-pillow/Pillow/blob/13.0.0/src/encode.c#L1312-L1319)).
- **Encoder (read).** RGB input is declared `JCS_RGB`; `jpeg_set_defaults` is called; `jpeg_set_quality(quality, TRUE)` only if a quality was given; subsampling factors are overwritten only for 4:4:4, 4:2:2, 4:2:0 ([`JpegEncode.c` L110–136](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/JpegEncode.c#L110-L136), [L148](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/JpegEncode.c#L148), [L211–250](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/JpegEncode.c#L211-L250)). Smoothing 0, standard Huffman tables ([L255–256](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/JpegEncode.c#L255-L256)).
- **Decoder (read).** Fast DCT and plain upsampling are selected only in draft mode ([`JpegDecode.c` L228–230](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/JpegDecode.c#L228-L230)); a normal `Image.open` uses libjpeg's defaults.

### OpenCV: `cv2.imencode(".jpg", img)`

- **Defaults (read).** `quality = 95`, `progressive = 0`, `optimize = 0`, `sampling_factor = 0` meaning libjpeg's default ([`grfmt_jpeg.cpp` L718–724](https://github.com/opencv/opencv/blob/5.1.0/modules/imgcodecs/src/grfmt_jpeg.cpp#L718-L724)).
- **Encoder (read).** `jpeg_set_defaults`, then `jpeg_set_quality(quality, TRUE)` always; sampling factors are overwritten only if `IMWRITE_JPEG_SAMPLING_FACTOR` was passed ([L816–834](https://github.com/opencv/opencv/blob/5.1.0/modules/imgcodecs/src/grfmt_jpeg.cpp#L816-L834)).
- **Channel order (read).** A 3-channel array is declared `JCS_EXT_BGR` to libjpeg ([L692–695](https://github.com/opencv/opencv/blob/5.1.0/modules/imgcodecs/src/grfmt_jpeg.cpp#L692-L695)), and decoding asks for `JCS_EXT_BGR` back ([L474–475](https://github.com/opencv/opencv/blob/5.1.0/modules/imgcodecs/src/grfmt_jpeg.cpp#L474-L475)). OpenCV itself converts nothing; libjpeg-turbo's colour conversion reads the bytes in BGR order. An RGB array passed in unchanged is therefore compressed with red and blue swapped: red gets blue's weight in luma and the other way round, and the error does not cancel when the caller reads the result back as RGB.

### What "quality" means in both (read)

Both call the same libjpeg-turbo functions, and `jcparam.c` is byte-identical between 3.1.2 and 3.2.0 and OpenCV's copy (checked with `cmp`).

- `jpeg_quality_scaling`: quality is clamped to 1..100, then `scale = 5000/quality` below 50 and `200 − 2·quality` from 50 up ([`jcparam.c` L132–152](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L132-L152)).
- Each entry of the standard luminance and chrominance tables ([L75–95](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L75-L95)) becomes `(base·scale + 50)/100`, at least 1, at most 255 in baseline mode ([L53–62](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L53-L62)).
- **Quality 100 is not lossless.** The scale is 0, so every table entry is 1: the DCT coefficients are still rounded to integers, the colour conversion to YCbCr is still rounded, and chroma is still subsampled.
- `jpeg_set_defaults` sets quality 75 ([L208](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L208)), the accurate integer DCT `JDCT_DEFAULT = JDCT_ISLOW` ([L254](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L254), [`jpeglib.h` L300–301](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jpeglib.h#L300-L301)), and for YCbCr the sampling factors 2×2, 1×1, 1×1, which is 4:2:0 ([L379](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jcparam.c#L379)).
- Decoding defaults to the same DCT and to fancy (triangle) chroma upsampling ([`jdapimin.c` L219–220](https://github.com/libjpeg-turbo/libjpeg-turbo/blob/3.1.2/src/jdapimin.c#L219-L220) in 3.1.2; L226–227 in 3.2.0).

So the only default that differs is the quality when none is passed: **75 in Pillow, 95 in OpenCV**. Both default to 4:2:0.

**Unknown:** whether each wheel's libjpeg-turbo was built with its SIMD code, and which other files changed between 3.1.2 and 3.2.0 in ways that could matter for other image sizes. The experiment only shows that the two builds agree on these images.

### scikit-image: `skimage.io.imsave`

- **No codec (read).** `imsave` hands the array to a plugin ([`io/_io.py` L160–206](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/io/_io.py#L160-L206)); the preferred plugin is imageio ([`manage_plugins.py` L49–51](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/io/manage_plugins.py#L49-L51)), which is `imageio.v3.imwrite` ([`imageio_plugin.py` L6](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/io/_plugins/imageio_plugin.py#L6)). For `.jpg` imageio's first choice is its Pillow plugin ([`extensions.py` L454–455](https://github.com/imageio/imageio/blob/v2.38.2/imageio/config/extensions.py#L454-L455)), which calls Pillow's `Image.save` with the keyword arguments it was given ([`pillow.py` L355](https://github.com/imageio/imageio/blob/v2.38.2/imageio/plugins/pillow.py#L355), [L500](https://github.com/imageio/imageio/blob/v2.38.2/imageio/plugins/pillow.py#L500)).
- **Measured.** The files written through scikit-image are byte-for-byte the files Pillow writes, for all 1000 images at every quality.
- scikit-image 0.26 warns that passing plugin arguments such as `quality` through `imsave` is deprecated. If another imageio backend or Pillow version is installed, "scikit-image JPEG" becomes that backend.

## 3. Gaussian noise

### scikit-image: `skimage.util.random_noise(image, mode="gaussian")`

- **Parameters (read).** The strength is a **variance**: `var`, default 0.01, with `mean` default 0 ([`noise.py` L147–149](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L147-L149)); the draw is `rng.normal(mean, var ** 0.5, image.shape)` ([L174–176](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L174-L176)). The default is therefore a standard deviation of 0.1 on the 0..1 scale, and a standard deviation `s` must be passed as `var=s**2`.
- **RNG (read).** `np.random.default_rng(rng)`; an integer seeds a PCG64 generator, `None` draws fresh entropy ([L39](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L39), [L135](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L135)). NumPy's normal sampler itself was not traced.
- **Range and dtype (read and measured).** The image is converted to float 0..1 ([L128–133](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L128-L133)), the noise is added, and with the default `clip=True` the sum is clipped to 0..1 ([L239–241](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/util/noise.py#L239-L241)). Output is float64, not rounded.
- Noise is drawn independently for every value, so every channel gets its own noise.

### OpenCV: `cv2.randn` and `cv2.add`

- **No add-noise function.** `cv2.randn(dst, mean, stddev)` only fills an array; the strength is a standard deviation in the array's own units ([`rand.cpp` L770–774](https://github.com/opencv/opencv/blob/5.1.0/modules/core/src/rand.cpp#L770-L774)).
- **RNG (read).** A thread-local `cv::RNG`, a multiply-with-carry generator, default state `0xffffffff` ([`operations.hpp` L405–406, L426–428](https://github.com/opencv/opencv/blob/5.1.0/modules/core/include/opencv2/core/operations.hpp#L405-L428)); `cv2.setRNGSeed` replaces it ([`rand.cpp` L752–759](https://github.com/opencv/opencv/blob/5.1.0/modules/core/src/rand.cpp#L752-L759)). Normal values come from the Ziggurat method in float32 ([L300–307](https://github.com/opencv/opencv/blob/5.1.0/modules/core/src/rand.cpp#L300-L307)).
- **dtype of the noise array decides the noise (read).** The float draw is scaled and stored with `saturate_cast<T>` ([L390–426](https://github.com/opencv/opencv/blob/5.1.0/modules/core/src/rand.cpp#L390-L426)), which rounds to nearest (`cvRound`) and saturates ([`saturate.hpp` L106–110](https://github.com/opencv/opencv/blob/5.1.0/modules/core/include/opencv2/core/saturate.hpp#L106-L110)). In a float32 array the noise is kept as drawn. In a uint8 array, a recipe often copied (`noise = np.zeros(img.shape, np.uint8); cv2.randn(noise, 0, s)`), every negative draw becomes 0: the noise is a half-normal with mean about 0.4·s.
- **Adding.** `cv2.add(img, noise, dtype=cv2.CV_8U)` saturates to 0..255 with the same rounding. `cvRound` rounds half to even on x86 ([`fast_math.hpp` L258–289](https://github.com/opencv/opencv/blob/5.1.0/modules/core/include/opencv2/core/fast_math.hpp#L258-L289)). **Unknown:** the internal path of `cv2.add` for a uint8 plus float32 pair was not traced line by line; its behaviour was measured instead (it matches a float64 sum rounded half to even except at float32 ties).

### Pillow: `Image.effect_noise` and `ImageChops.add`

- **No add-noise function.** `Image.effect_noise(size, sigma)` returns one grey (mode `L`) image of Gaussian noise centred on 128; `sigma` is a standard deviation in grey levels ([`Image.py` L3980–3988](https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/Image.py#L3980-L3988)).
- **RNG (read).** The Marsaglia polar method on the C library's `rand()` ([`Effects.c` L75–114](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Effects.c#L75-L114), draws on L101–102). The second value of each pair is computed (`next`, L107) but `nextok` is never set, so it is never used: every pixel draws a fresh pair. This costs time, not correctness. **Measured:** replaying the `rand()` stream with this formula reproduces Pillow's plane exactly. Pillow never calls `srand` (no occurrence in `src/`) and offers no seed argument: the noise depends on the process-wide libc state. It can only be repeated by calling libc `srand` from outside Pillow, as `src/p3_perturb.py` does through `ctypes`. glibc treats `srand(0)` as `srand(1)`.
- **Rounding (read).** The value is stored as `CLIP8(128 + sigma * this)` into a uint8 ([L109](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Effects.c#L109); `CLIP8` in [`ImagingUtils.h` L31](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/ImagingUtils.h#L31)). The conversion drops the fraction, so the stored noise is `floor(sigma·z)`: its mean is −0.5 grey level whatever sigma is, and any negative draw, however small, becomes −1. The noise image can only hold −128..+127. **Measured:** the returned plane equals `floor` of the replayed exact values in every value tested and never their rounding; the draw before this line is unbiased and the adding step after it is exact (`results/audit.txt`, section C). The shift is therefore in this line of Pillow, not in the recipe that uses it.
- **Adding.** `ImageChops.add(image, noise, scale=1.0, offset=-128)` computes `(a + b)/scale + offset` and clips to 0..255 ([`ImageChops.py` L142–156](https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/ImageChops.py#L142-L156), [`Chops.c` L22–44, L149–151](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Chops.c#L22-L151)); `offset` is parsed as an integer ([`_imaging.c` L3003–3011](https://github.com/python-pillow/Pillow/blob/13.0.0/src/_imaging.c#L3003-L3011)).
- **A second trap (read).** Converting a float image (mode `F`) to mode `L` clips and then drops the fraction, `(UINT8)v` ([`Convert.c` L655–668](https://github.com/python-pillow/Pillow/blob/13.0.0/src/libImaging/Convert.c#L655-L668)). A noise sum made in floats and converted this way is 0.5 too low on average, like NumPy's `.astype(np.uint8)`.
- One call gives one grey plane. The experiment draws three planes per image so that the channels are independent; one plane reused for the three channels would give fully correlated noise.

### Noise side by side

| | scikit-image | OpenCV | Pillow |
|---|---|---|---|
| One-call function | `random_noise` | none (`randn` + `add`) | none (`effect_noise` + `ImageChops.add`) |
| Strength parameter | **variance**, 0..1 scale, default 0.01 | std, array units | std, grey levels |
| RNG | NumPy PCG64 | OpenCV multiply-with-carry | libc `rand()` |
| Seeding | `rng=` argument | `cv2.setRNGSeed` | none in the API |
| Normal sampler | NumPy (not traced) | Ziggurat, float32 | Marsaglia polar, double |
| Noise before adding | float64 | float32, or rounded and clipped if the array is integer | `floor`, clipped to −128..127 |
| Output | float64 in 0..1, clipped, not rounded | uint8, round half to even, saturated | uint8, clipped |

## Unknown, stated once more

- Whether the OpenCV wheel compiles the IPP Gaussian path; whether either wheel's libjpeg-turbo uses SIMD.
- The internals of `cv2.add` for mixed dtypes and of NumPy's normal sampler.
- Behaviour of other versions, other platforms (ARM builds use different `cvRound` code), other image sizes and non-uint8 inputs. Everything above was read for the tags in the table and measured on x86-64 Linux only.
