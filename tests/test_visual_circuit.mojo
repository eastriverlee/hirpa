"""Mojo TestSuite for ImageEncoder and procedural shape_synth visual scenes."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from src.data.shape_synth import generate_visual_shape_scene
from src.model.signals.image import ImageEncoder
from src.tensor import FloatStorage
from src.training.mirror_world import LinearCongruentialGenerator


def test_image_encoder_produces_finite_patch_embeddings() raises:
    var encoder = ImageEncoder(d=32, patch_size=16)
    assert_equal(encoder.token_count(64, 32), 1 + 4 * 2)

    var pixels = FloatStorage(64 * 32 * 4)
    for index in range(64 * 32 * 4):
        pixels[index] = Float32(index % 255) / Float32(255.0)
    var output = FloatStorage(encoder.token_count(64, 32) * 32)
    encoder.encode(64, 32, pixels, output)

    var diff_found = False
    for dim in range(32):
        var a = output[1 * 32 + dim]
        var b = output[2 * 32 + dim]
        assert_true(a == a and b == b)
        if a != b:
            diff_found = True
    assert_true(diff_found)
    pixels.free()
    output.free()


def test_shape_synth_clear_and_occluded_scenes() raises:
    var rng = LinearCongruentialGenerator(UInt64(42))
    var clear = generate_visual_shape_scene(64, 64, "ko", False, rng)
    assert_equal(len(clear.pixels), 64 * 64 * 4)
    assert_false(clear.expects_abstain)
    assert_equal(clear.occluded_description, "")
    assert_true(clear.answer.byte_length() > 0)

    var occluded = generate_visual_shape_scene(64, 64, "en", True, rng)
    assert_equal(len(occluded.pixels), 64 * 64 * 4)
    assert_true(occluded.expects_abstain)
    assert_true(occluded.occluded_description.byte_length() > 0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_image_encoder_produces_finite_patch_embeddings]()
    suite.test[test_shape_synth_clear_and_occluded_scenes]()
    suite^.run()
