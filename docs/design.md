# libmug design

How libmug finds faces and makes their vectors, how its two networks are stored,
and what the kernels under them do. [README.md](../README.md) has the overview
and the API at a glance. The headers in `include/libmug/` own the exact
contracts, and each source file's `// Purpose:` comment owns its own rules;
this document holds what spans them.

## Pictures

libmug reads pixels where the caller decoded them, through an `image_view`: a
pointer, a size and a stride, never a copy. Three formats cover what decoders
produce: packed blue, green and red with a fourth byte ignored (`bgrx8`), NV12
(`nv12`), and one plane of luma (`gray8`); NV12 and gray may be coded at video's
limited range. A view carries the EXIF orientation the picture is shown in, and
everything libmug reports is upright - in the pixels of the picture as shown -
whatever the view's orientation, so an application never turns a picture to find
its faces. `image_view::part` views part of a picture in place, keeping its
orientation; for NV12 the part starts on even coordinates, which its chroma
needs.

`upright_map` is the orientation as an affine map of pixel centres, from stored
pixels to shown ones, and both detection and recognition go through it: a stored
turn changes neither what is found nor any vector, to rounding.

## Detection

1. **Luminance.** The picture's luma, reduced so its long edge is at most
   `detect_options::edge` (640), by averaging areas: each output sample's source
   samples weighed in 256ths, down the columns and then across, each pass
   rounded to bytes. A packed row is weighed to luma - BT.601, 29, 150 and 77 in
   256ths - as it is read, so colour is never reduced; NV12's and gray's luma
   plane is reduced as it stands, and limited range brought to full range after.
   One picture reads as one plane whichever way it was decoded.
2. **Upright.** The small plane is turned as the picture is shown: YuNet finds
   upright faces.
3. **The network.** YuNet, as [the networks](#the-networks) describes, over the
   plane padded to multiples of 32.
4. **Selection.** libfacedetection's: a candidate's score is the square root of
   its face and objectness sigmoids; those at or above
   `detect_options::confidence` are sorted by score, at most 1000 kept, and a box
   overlapping a better one by more than 45% of their union dropped, at most 512
   kept. Boxes and landmarks stay in floating point - libfacedetection's own
   output truncates them to whole pixels of the plane, several pixels of the
   picture.
5. **The picture's pixels.** Each box and landmark scaled to the shown picture;
   a face narrower or shorter than `detect_options::min_face_edge` of the short
   edge dropped.
6. **Order.** `order_faces`: left to right, top to bottom, larger first,
   compared in whole pixels, so a picture read again at another size lists its
   faces the same way. The network's own order follows its scores.

On a grey picture - each pixel's luma in all three colours - libmug finds
exactly what libfacedetection's own Highway detector finds, to the whole pixels
libfacedetection reports in; on colour it finds every face libfacedetection is
sure of, in the same place, and nothing else.

## Recognition

1. **Alignment.** `template_fit`: the similarity - rotation, one scale and
   translation - fitted by least squares to carry five upright landmarks onto
   the template SFace was trained with, ArcFace's landmarks in a 112-pixel crop.
   It is Umeyama's fit in closed form for five points, which OpenCV's
   `FaceRecognizerSF` computes with an SVD; the template's mean is OpenCV's
   rounded one. It is declared with detection, so a build with
   `LIBMUG_RECOGNITION` off still has it: low-ban places its face importance in
   this frame.
2. **The crop.** `sample_crop`: 112 by 112 pixels of red, green and blue,
   sampled bilinearly through the fit after `upright_map`, pixel centres at whole
   coordinates and black past the picture's edge, as `warpAffine` samples them.
   NV12 is converted as BT.601 per tap; a gray picture's crop is its luma in all
   three. A crop more than `max_outside` past the picture is refused, so a face
   at the edge does not become a vector of mostly black.
3. **The network.** SFace, as [the networks](#the-networks) describes, to 128
   values, normalised in double precision, so the cosine of two faces is their
   dot product. A network that gives anything not finite gives no vector.

`model_id()` is one number for everything a vector depends on: both networks'
weights - the hashes the converter records - and how libmug finds, aligns,
samples and prepares a face, which `pipeline_version` in `embed.cpp` stands for
and moves with. Vectors are compared only when their ids agree; an application
that changes how it decodes the pictures libmug reads folds that into its own id
over libmug's.

## The networks

[tools/models.py](../tools/models.py) converts both as the build runs, each into
a translation unit holding one [blob](#the-blob) as an array of 64-bit words and
the blob's hash.

**YuNet** is libfacedetection's network: a first layer over each pixel's 3x3
neighbourhood at every other pixel, pairs of a pointwise and a depthwise
convolution, four max pools to strides of 8, 16 and 32, a feature pyramid adding
each level to the one above it, and at each level four heads - face,
objectness, box and five landmarks - each its own pair. Its weights are read
from the C++ source libfacedetection ships them in and stored at single
precision, 217 KB. libmug runs it with two changes that compute what the
original does:

- Its first layer reads luma: libfacedetection's reads blue, green and red, and
  a grey pixel is all three alike, so the three weights of each tap are summed
  into one and the layer reads nine samples rather than 27.
- The four heads of a level - 1, 1, 4 and 10 channels - run as one pointwise
  layer of 16 outputs and one depthwise layer of 16 channels.

**SFace** is a chain of fourteen convolutions - a 3x3 over the crop's colour,
then thirteen pairs of a depthwise and a pointwise, each with PReLU, to 7 by 7
by 1024 - and a fully connected layer to 128. The converter reads its ONNX file
by hand, refusing anything but this chain, folds every batch normalization into
the layer beside it, which is exact, drops dropout, and reorders the fully
connected layer's inputs to the order libmug's tensors keep. It then stores each
layer as small as the vectors allow:

| Layers | Share of the weights | Stored as |
|---|---|---|
| The first convolution and the depthwise convolutions | 0.5% | Half precision |
| The pointwise convolutions | 33% | 8-bit integers, blocks of 32 inputs, a half-precision step each |
| The fully connected layer | 67% | 4-bit integers, blocks of 64 inputs, a half-precision step each |
| Biases, PReLU slopes, the input's range | - | Half or single precision |

Each block's step is its largest magnitude over the largest integer, the
integers symmetric. The blob is 6.9 MB, where SFace's ONNX file is 38.7 MB at
single precision. Over the 6,000 pairs of LFW's verification protocol, the
vectors agree with single precision's by a cosine of 0.998 at worst and 0.9995
at the median, and the pairs SFace's threshold of 0.363 decides, it decides
alike but for 2: verification accuracy is single precision's to a tenth of a
point. The OpenCV vector the tests hold, of a picture made of waves, agrees to
0.998.

The pointwise layers' integers are expanded to single precision as the network
is read, once a process, 12.6 MB; the fully connected layer is computed from
its nibbles as stored.

## The blob

Little-endian and four-byte aligned throughout: the magic `MUG1` and the number
of tensors, then each tensor - its name's length and name, its encoding, block,
rank, dimensions and byte count, and its payload. The encodings:

| Encoding | Payload |
|---|---|
| `f32`, `f16`, `i32` | The values, row by row |
| `q8` | Signed bytes, row by row, then each block's step at half precision |
| `q4` | Each integer plus 8, two to a byte: element j of a block of 64 in byte j's low nibble and element j + 32 in its high one; then each block's step at half precision |

A network's tensors are `L<i>.weight`, `L<i>.bias` and, for SFace, `L<i>.slope`,
with a `layers` table of what each layer is, and SFace's `input`, the scale and
offset that bring 0 to 255 into its range. [blob.cpp](../src/blob.cpp) checks
every size against the bytes there, and a network whose table and tensors do not
chain refuses to load: a damaged build finds no face rather than reading past
its weights.

## The kernels

[kernels.cpp](../src/kernels.cpp) is written once over Highway and compiled for
each instruction set libmug dispatches to - SSE2 and AVX2 on x64, SSE2 on x86,
NEON on ARM64 - the best the processor has chosen at run time. Every other set
Highway offers is left out: AVX-512's wider vectors do not speed these layers on
most processors that have them, and each set is another copy of every kernel.

Tensors are rows of pixels, each pixel's channels together, a multiple of 16 of
them, the padding zero, so every kernel vectorizes across channels:

- **Pointwise**, a product of pixels by weights - nearly all of both networks'
  arithmetic - holds a tile of outputs in registers while it walks the inputs:
  six pixels by sixteen channels where sixteen vector registers hold eight
  floats each, three where they hold four. The weights are packed as panels of
  sixteen outputs. Where a layer's inputs overflow the cache and its weights fit
  it, the pixels are taken a block at a time, each block read for every panel.
  Most of SFace's 1x1 layers run at 110 to 135 GFLOPS on one AVX2 core, near its
  peak.
- **Depthwise** 3x3, padded by one, of stride 1 or 2; **max pool**; **upsample
  and add**, in place.
- **4-bit fully connected**: four outputs at a time share each load of the
  input; a block's sum is taken over its nibbles as stored, and 8 times the
  block's sum of the input taken from it once.
- **Luma** of packed pixels, each pixel one 32-bit lane and its weighted sum two
  multiply-adds of 16-bit pairs; and the area reduction's weighted rows.

Each output's sum runs in one order whatever the vector width, so the
instruction sets differ by rounding alone - a fused multiply-add where the set
has one - and vectors agree across them to a cosine of 0.99999.

MSVC, which has no per-function target attribute, keeps a vector constant that
a loop carries in memory, half by half, and reads it back whole at every use,
which stalls each one; Highway's interleaved loads do the same. The kernels
therefore make their constants inside the loops that use them, derive what a
mask would give from shifts, and load pixels whole: each was several times
slower under AVX2 than SSE2 before.

libmug's own targets are compiled for speed in every configuration, whatever a
consumer's flags favour elsewhere (`LIBMUG_OPTIMIZE`): optimised in Debug, where
Highway's operations are functions until inlined and one face takes seconds;
and in Release never for size and never with MSVC's `/GL`, either of which costs
the kernels a tenth of their speed. A consumer's own targets keep their flags.

## What it costs

On one core of a Ryzen 9 5900XT, with AVX2:

| Step | Time |
|---|---|
| Finding the faces in a 550 by 375 picture, unreduced | 7 ms; libfacedetection's Highway detector takes 14 ms |
| Luma of a 1600 by 1067 packed picture | 0.2 ms |
| One face's crop and vector | 11 ms; SFace through ncnn at single precision takes 12.5 ms for the network alone |

The networks' weights add 7.1 MB to a binary.

## How it is held to its references

- Every kernel against a plain loop, under every instruction set the build
  dispatches to that the processor runs.
- The detector against libfacedetection's own Highway detector, built from the
  same pinned archive for the tests alone: exactly, on grey pictures, and closely
  on colour, over libfacedetection's sample photographs.
- SFace's vector against OpenCV's `FaceRecognizerSF`, of the same face in the
  same picture, and against itself whatever the picture's orientation and
  whichever instruction set runs it.
- Luma, orientation, views and the stable order directly.
