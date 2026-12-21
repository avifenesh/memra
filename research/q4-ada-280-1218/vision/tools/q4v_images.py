import os, sys, io, json, urllib.request
from PIL import Image, ImageDraw, ImageFont
d = sys.argv[1]; os.makedirs(d, exist_ok=True)
UA = {"User-Agent": "memra-parity-fetch/1.0"}
def fetch(url):
    return Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())).convert("RGB")
def fit(im, w, h):
    # center-crop to the target aspect, then resize to an exact multiple of 32 (no resize in either preprocessor)
    sw, sh = im.size; ta = w / h
    if sw / sh > ta:
        nw = int(sh * ta); im = im.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
    else:
        nh = int(sw / ta); im = im.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
    return im.resize((w, h), Image.BICUBIC)
srcs = {
  "stop_sign.png": ("https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/stop_sign.jpg", 640, 480),
  "cherry_blossom.png": ("https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/cherry_blossom.jpg", 512, 704),
}
for name, (url, w, h) in srcs.items():
    fit(fetch(url), w, h).save(os.path.join(d, name))
# bar chart drawn directly (axes, gridlines, labels, legend)
try:
    F = lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s)
    F(12)
except Exception:
    F = lambda s: ImageFont.load_default()
im = Image.new("RGB", (640, 480), "white"); dr = ImageDraw.Draw(im)
q = ["Q1", "Q2", "Q3", "Q4"]; a = [12.5, 18.2, 9.7, 22.4]; b = [10.1, 14.8, 16.3, 19.9]
x0, y0, x1, y1 = 80, 60, 600, 420; ymax = 25.0
dr.text((150, 18), "Quarterly revenue by region, 2025", fill="black", font=F(18))
for v in range(0, 26, 5):
    y = y1 - (y1 - y0) * v / ymax
    dr.line([x0, y, x1, y], fill=(225, 225, 225)); dr.text((x0 - 30, y - 8), str(v), fill="black", font=F(13))
dr.line([x0, y0, x0, y1], fill="black"); dr.line([x0, y1, x1, y1], fill="black")
dr.text((8, 200), "Revenue", fill="black", font=F(13)); dr.text((8, 218), "(M$)", fill="black", font=F(13))
slot = (x1 - x0) / 4
for i in range(4):
    cx = x0 + slot * (i + 0.5)
    for val, off, col in ((a[i], -38, (31, 119, 180)), (b[i], 2, (255, 127, 14))):
        top = y1 - (y1 - y0) * val / ymax
        dr.rectangle([cx + off, top, cx + off + 36, y1], fill=col)
    dr.text((cx - 10, y1 + 8), q[i], fill="black", font=F(14))
dr.rectangle([470, 70, 590, 120], outline="black", fill="white")
dr.rectangle([480, 80, 496, 92], fill=(31, 119, 180)); dr.text((504, 78), "North", fill="black", font=F(13))
dr.rectangle([480, 100, 496, 112], fill=(255, 127, 14)); dr.text((504, 98), "South", fill="black", font=F(13))
im.save(os.path.join(d, "chart.png"))
# terminal screenshot
W, H = 832, 512
im = Image.new("RGB", (W, H), (30, 30, 30)); dr = ImageDraw.Draw(im)
try:
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 16)
except Exception:
    f = ImageFont.load_default()
dr.rectangle([0, 0, W, 28], fill=(60, 60, 60)); dr.text((10, 5), "user@build-01: ~/service", fill=(220, 220, 220), font=f)
lines = ["$ make test", "go test ./...", "ok   example.com/service/api     0.412s",
         "--- FAIL: TestCheckoutTotal (0.00s)", "    cart_test.go:47: expected total 129.95, got 119.95",
         "FAIL example.com/service/cart    0.087s", "ok   example.com/service/store   1.208s",
         "FAIL", "make: *** [Makefile:12: test] Error 1", "$ "]
cols = [(200,200,200),(200,200,200),(120,220,120),(240,110,110),(240,110,110),(240,110,110),(120,220,120),(240,110,110),(240,180,90),(200,200,200)]
for i, (l, c) in enumerate(zip(lines, cols)):
    dr.text((14, 44 + 24 * i), l, fill=c, font=f)
im.save(os.path.join(d, "terminal.png"))
cases = [
  {"name": "stop_sign", "images": ["stop_sign.png"], "question": "Describe this photo in two sentences."},
  {"name": "cherry_blossom", "images": ["cherry_blossom.png"], "question": "What is shown in this picture, and what season is it likely to be?"},
  {"name": "chart", "images": ["chart.png"], "question": "Which region had higher revenue in Q3, and by how much?"},
  {"name": "terminal", "images": ["terminal.png"], "question": "Which test failed, and what was the error message?"},
  {"name": "two_images", "images": ["stop_sign.png", "chart.png"], "question": "In one sentence each, what is in the first image and what is in the second?"},
  {"name": "text_only", "images": [], "question": "Name three primary colors."},
]
json.dump(cases, open(os.path.join(d, "cases.json"), "w"), indent=1)
print(sorted(os.listdir(d)))