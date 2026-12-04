import unittest

from lvc import png as pnglib


def _make_rgb(w, h, seed=0):
    return bytes(((x * 13 + y * 7 + seed) & 0xFF) for y in range(h) for x in range(w * 3))


class PngTest(unittest.TestCase):
    def test_roundtrip(self):
        w, h = 11, 7
        rgb = _make_rgb(w, h)
        blob = pnglib.encode_rgb(w, h, rgb)
        w2, h2, out = pnglib.read_png(blob)
        self.assertEqual((w2, h2), (w, h))
        self.assertEqual(bytes(out), rgb)

    def test_stride_sampling(self):
        w, h = 8, 6
        rgb = _make_rgb(w, h)
        blob = pnglib.encode_rgb(w, h, rgb)
        w2, h2, out = pnglib.read_png(blob, stride=2)
        self.assertEqual((w2, h2), (4, 3))
        # 抽样点必须等于原图对应像素
        for y in range(h2):
            for x in range(w2):
                src = ((y * 2) * w + x * 2) * 3
                dst = (y * w2 + x) * 3
                self.assertEqual(bytes(out[dst : dst + 3]), rgb[src : src + 3])

    def test_rejects_non_png(self):
        with self.assertRaises(ValueError):
            pnglib.read_png(b"not a png")


if __name__ == "__main__":
    unittest.main()
