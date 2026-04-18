# Vision Input: Raw Pixel Stream + Shape Synthesis

Design notes for HIRPA's visual modality. Archives the reasoning behind a
**from-scratch raw-pixel encoder** paired with a **synthetic
geometric-shape dataset** for training spatial reasoning.

## Why not the standard recipes

The usual multimodal LLM recipe is **pretrained vision encoder + projection
adapter** (LLaVA / BLIP-2 / Flamingo style). SigLIP-ViT-B frozen with a small
projection is the cheap variant — ~86M frozen params plus a ~1M projection MLP.

Three reasons this doesn't fit HIRPA:

1. **Philosophical.** The project's identity is *from scratch, architectural
   novelty*. Loading someone else's pretrained visual prior short-circuits
   exactly the experiment we're running: "can state-based memory learn to
   see?"
2. **Format mismatch.** Pretrained encoders produce embeddings in their own
   training-objective-shaped space (CLIP = image-caption contrastive, DINOv2 =
   self-supervised). A projection bridges the dimension but not the semantic
   shape — HIRPA's training signal may want a different geometry that frozen
   weights can't provide.
3. **Precision loss.** Standard ViTs resize input to 224² or 336², destroying
   aspect ratio. Patches at 16×16 leave ±8 pixel uncertainty in coordinates.
   Unsuitable for pointing / GUI / physical-AI tasks where exact positions
   matter.

## Patching is a transformer-cost artifact

Vision transformers use 16×16 patches because attention is O(N²) and pixel-
level N = 50K makes 25G ops per layer — intractable. HIRPA has no such cost:
state-based memory is O(1) per turn, so long sequences are cheap. **The only
reason to patch at all disappears.** The downsides (coordinate imprecision,
aspect-ratio destruction, boundary information loss) remain. So: don't
patch — feed native-resolution pixels.

## Proposed encoding

```
ImageSignal contents:
  width: Int
  height: Int
  pixels: Bytes    # H · W · 4 raw RGBA

ImageEncoder.encode() output:
  [ dim_token,                           # metadata: Linear[2→d]([H/H_max, W/W_max])
    pixel(0, 0), pixel(0, 1), ..., pixel(0, W-1),   # row-major scanline
    pixel(1, 0), ..., pixel(H-1, W-1) ]
  →  Float2D [1 + H·W, d]

pixel(row, col) = Linear[4→d](RGBA) + PositionEncode2D(row, col, H, W)
```

**Learnable weights (tiny)**:
- `Linear[4→1024]` pixel RGBA → embedding: 5K params
- `Linear[2→1024]` (H, W) → metadata token: 3K params
- Position encoding: sinusoidal 2D (no learned weights) or small learnable MLP
  (~100K params)
- **Total ~100K params.** ~0.02% of HIRPA's 600M core.

**Why a separate metadata token instead of encoding (H, W) per pixel**: the
model gets global canvas size as the first thing it sees, before any pixel.
Simpler than repeating (H, W) in every pixel's embedding, and lets the model
condition its processing on canvas dimensions.

**Position encoding**: 2D sinusoidal over normalized `(row/H, col/W)` is
resolution-agnostic — model trained on 64² can handle 1024² with the same
encoding. Fourier features are another natural choice.

## Pixel storage and normalization

**On-wire / Signal field**: `pixels: Bytes`, uint8 RGBA in row-major scanline
order (`H · W · 4` bytes). Alpha is kept because transparency genuinely
matters for our target use cases:
- GUI screenshots carry alpha on window chrome, icons, overlays
- Synthesized training scenes can composite shapes with soft edges or
  partial opacity as additional signal
- PNG inputs preserve their alpha round-trip through the encoder

If a source image lacks an alpha channel (JPEG, plain RGB), pad with
`A = 255` (fully opaque). Cost is modest — 33% more storage per pixel and
~1K more encoder params (`Linear[4→d]` vs `Linear[3→d]`).

**Encoder entry**: uint8 → float32 → divide by 255 → `[0, 1]`. This simple
global normalization works because:
- It's intuitive (0 = black, 1 = white) and keeps the input bounded.
- The synthetic shape generator controls the data distribution; no surprise
  statistics need correction.
- Standard ImageNet-style mean/std normalization assumes natural-image
  statistics that don't match shape synthesis. Don't apply it.

Alternative `[-1, 1]` (`2·x/255 - 1`) is interchangeable; preferred only if
training shows convergence issues with `[0, 1]`.

**Color space**: RGBA, no HSV/Lab conversion. The Linear[4→d] layer learns
whatever internal color representation is useful. HSV's hue wrap-around is
awkward for neural nets, and ground-truth colors in shape synthesis are
specified in RGB — no reason to convert.

**Background variance**: if synthetic shapes on uniform backgrounds create
a bias the model can't overcome, address it at the **data-generator** level
by randomizing background colors (gray, pastels, noise), not at the
normalizer. Per-image mean subtraction is a fallback if generator-side
variance proves insufficient; not applied by default.

**Concrete ImageSignal signature**:

```mojo
struct ImageSignal(Signal):
    var kind: Kind                # typically Data
    var subject_id: Optional[Int]
    var width: Int
    var height: Int
    var pixels: Bytes             # H · W · 4 uint8 RGBA, scanline

    fn encode(self, reg) raises -> Float2D:
        return reg.image.encode(self.width, self.height, self.pixels)
```

Encoder internally: uint8 → float32, `/255`, `Linear[4→d]`, add 2D position
encoding, prepend metadata token, return `Float2D [1 + H·W, d]`.

## Training: synthetic geometric shapes

The problem with from-scratch vision: where does training signal come from?
No pretrained prior, no captions, limited compute for millions of images.

**Solution**: synthetic shape datasets where every answer is verifiable from
the generator's ground truth. No LLM labeling, no captioning cost — each
scene ships with perfect labels.

### Scene generator

```
SceneSpec:
  canvas: (width, height) in {64, 128, 256, 512, 1024, ...}
  shapes: List[Shape]

Shape:
  kind: Circle | Rectangle | Triangle | Ellipse | Star | Line | Polygon
  color: RGB (named or arbitrary)
  position: (center_x, center_y)
  size: scalar or (width, height)
  rotation: radians (optional)
```

Rendering: pure Mojo or Python interop (Pillow / Cairo / `skia`). Output is
raw RGB pixels; the generator also writes the ground-truth spec to pair with
the image.

### Task taxonomy (all verifiable)

| Category | Example prompt | Output format |
|---|---|---|
| Detection | "How many shapes are in this image?" | integer |
| Identification | "List every shape and its color." | structured text |
| Localization | "Bounding box of the red circle." | `(x, y, w, h)` |
| Relational | "Bounding box of the shape directly above the blue square." | `(x, y, w, h)` |
| Comparison | "Which shape is the largest?" | shape description + bbox |
| Counting | "How many triangles are red?" | integer |
| Negation | "List every non-red shape's position." | list of coords |
| Overlap | "Which shapes overlap?" | list of shape pairs |
| Generation | "Where could a green square fit above the blue circle?" | suggested coords |

Every answer is numerically checkable against the scene's generator output.
Loss signal is clean; evaluation is exact (IoU for bboxes, coordinate
distance for pointing, exact-match for identification).

### Curriculum

```
L0: 1 shape,  64×64,    identification only
L1: 2 shapes, 128×128,  localization added
L2: 3-5 shapes, 256×256, spatial relations ("above" / "below" / "next to")
L3: 5-10 shapes, 512×512, overlap detection, counting with conditions
L4: 10-30 shapes, 1024×1024, compound queries
     ("bounding box of the smallest rectangle to the left of the red circle")
L5: generation ("place a blue square where it doesn't overlap any other shape")
```

Progression is purely generator-side — same model trains across levels. Tests
how far HIRPA's state-based memory can scale spatial reasoning.

## Integration with HIRPA

- **Kind**: `Data` (per §5.4 — image is content payload, machine-level)
- **Subject**: the agent the content is attributed to (usually the assistant
  receiving the image; in narrative mode, a character observing a scene)
- **Signal type**: `ImageSignal(Signal)` with `width`, `height`, `pixels`
  fields plus the `kind` and `subject_id` common to all Signals
- **Encoder**: `ImageEncoder` in `src/model/signals/image.mojo`. Pure learned
  linear projections + sinusoidal position encoding. No external model
  downloads.
- **Data pipeline**: `src/data/shape_synth.mojo` generator. Slots under
  §5.1 Level 1.7 "visual verifiable tasks" (a sibling of Level 1.5 char
  reasoning).
- **Evaluation**: new benchmark `ShapeReasoning` under §6.2, alongside
  `SimpleStrawberry` and `IFEval`. Measures detection, localization,
  relational reasoning, and pointing precision.

## Resolution / compute trade-offs

At native resolution pixel streams can be long:
- 64×64 = 4,096 tokens / image
- 224×224 = 50,176 tokens / image
- 1920×1080 = 2,073,600 tokens / image

HIRPA's 1M-char context comfortably holds ~200 low-resolution images or a
handful of HD screenshots. Training batch size tunes accordingly — small
canvases for bulk pretraining, larger ones for targeted tasks.

If long streams prove problematic during training (not inference), fall back
to **finer-than-standard patching** (4×4 or 2×2) as an intermediate step —
still preserves most coordinate precision while cutting stream length by
16-64×. Retain `ImageSignal.resolution: Pixel | Fine | Standard | Coarse` as
a caller-selectable knob so the API doesn't need to change when the trade-off
is re-tuned.

## Baseline comparison (ablation)

To anchor the research claim, run the same ShapeReasoning suite against a
control model that swaps the raw-pixel encoder for a pretrained DINOv2 /
SigLIP + projection. Lets us answer: *does HIRPA's from-scratch raw-pixel
path match or beat the conventional pretrained-adapter recipe on the tasks
we care about?* If yes, the philosophy holds at small scale. If not, we learn
where and why pretrained priors matter.

## Open questions

- **2D inductive bias**. Scanline order gives sequence proximity but not true
  2D adjacency. Sufficient with sinusoidal 2D position encoding, or do we
  need row-boundary markers / 2D-aware inner recursion?
- **Aspect ratio extremes**. Does the metadata token alone convey "this is a
  very wide image" well, or does the position-encoding normalization need
  aspect-aware tweaking?
- **Resolution ablation**. At what resolution does accuracy plateau for each
  task? (Pointing likely needs 1×1, counting might be fine at 4×4.)
- **Inner-recursion compression behavior**. HIRPA's inner recursion
  compresses long char streams into `v_0`. Does it do the analogous job on
  pixel streams? Test by reading `v_0` after a pixel-stream turn and checking
  whether it linearly decodes back to the key scene facts.
- **Cross-modality slot semantics**. When an `ImageSignal` updates slots
  (§2.3), do slots develop visual-feature regions or does everything stay
  mixed with text features? Might bear on whether we need separate slot
  subspaces per modality or trust fractal unification.

## Not decided here

- Final resolution default for the `resolution` knob.
- Whether to render shapes in pure Mojo or use Python interop (Pillow / Cairo
  are both fine; decision deferred to §M3.5 / V implementation).
- Exact benchmark suite composition for `ShapeReasoning`.
