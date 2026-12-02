#!/usr/bin/env python3
"""活人感照片：把几张生活照变成像本人、像实拍的形象照。

子命令：
  check     本机检查照片，裁出参考图（不花钱、照片不出电脑）
  identity  记下这个人的固定描述（性别、发型、眼镜、衣服、背景）
  shoot     出图。不带 --confirm 只报价；带了才真的花钱
  cover     照几张喜欢的封面样式，给新主题做一张带标题的封面。同样不带 --confirm 只报价
  page      生成看图页

人脸检测和比对用 OpenCV 的 YuNet、SFace 两个开源模型，只在本机运行。
出图走 EVOLINK 的 GPT Image 2.5，需要环境变量 EVOLINK_API_KEY。
"""
import argparse
import datetime
import hashlib
import html
import http.client
import io
import json
import os
import platform
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = SKILL_DIR / "assets" / "models"
DETECTOR = ("face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")
RECOGNIZER = ("face_recognition_sface_2021dec_int8.onnx", "2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a")

# 相似度的两条线。0.363 是 OpenCV 官方示例给的“同一个人”的线；
# 0.60 是经验值，只在少量样本上对过，当提醒用，不当放行条件。见 references/likeness-score.md
SAME_PERSON = 0.363
LOOKS_LIKE = 0.60

# 照片检查的经验线
MIN_FACE_PX = 100        # 脸宽不到这么多像素，算太小
SHARP_MIN = 60.0         # 摆正后的脸，拉普拉斯方差低于这个数算糊
FRONTAL_TOL = 0.13       # 鼻尖在两眼之间的位置偏离正中多少以内算正脸
MAX_REFS = 4

API_BASE = os.environ.get("EVOLINK_BASE_URL", "https://api.evolink.ai").rstrip("/")
UPLOAD_URL = "https://files-api.evolink.ai/api/v1/files/upload/stream"
MODEL = "gpt-image-2.5-sunburst"
CREDITS_PER_IMAGE = 12.0  # 3:4、2K、xhigh 实测每张约 11.8 积分；1 积分约 0.1 元
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
PENDING = ("submitted", "pending", "processing", "queued", "running")

SCENES = {
    "头像": ("head", "{Who} sits in front of {bg} and looks straight into the camera with a warm, relaxed smile."),
    "指上方": ("half", "{Who} stands in front of {bg} and points up toward the empty space above {him} with {his} right index finger, "
                      "looking into the camera with an excited, open-mouthed smile."),
    "大笑": ("half", "{Who} laughs out loud at the camera, mouth wide open showing {his} teeth, eyes crinkled, one hand touching {his} chest."),
    "惊讶": ("half", "{Who} looks into the camera in surprise, eyebrows raised high and mouth open, "
                    "both hands raised beside {his} face with palms open."),
    "思考": ("half", "{Who} looks slightly up and to the side, thinking, with one hand on {his} chin and a small frown."),
    "大拇指": ("half", "{Who} gives the camera a thumbs-up with {his} right hand and a confident grin."),
    "摊手": ("half", "{Who} holds both hands open in front of {him} at waist height, palms up, as if presenting something, "
                    "smiling and talking to the camera."),
}
SCENE_ZH = {
    "头像": "看镜头、温和放松地笑，头肩照，脸在正中间",
    "指上方": "右手食指指向头顶上方的空白处，看镜头兴奋地笑、嘴张开",
    "大笑": "对着镜头大笑，嘴张大露牙，眼睛笑眯，一只手按在胸口",
    "惊讶": "看镜头一脸惊讶，眉毛扬起、嘴张开，双手张开举在脸两边",
    "思考": "稍微往上侧方看，在想事情，一只手托下巴，微微皱眉",
    "大拇指": "右手对镜头竖大拇指，自信地咧嘴笑",
    "摊手": "双手在腰前摊开、掌心朝上，像在介绍东西，边笑边对镜头说话",
}
PRONOUNS = {"he": ("he", "him", "his"), "she": ("she", "her", "her"), "they": ("they", "them", "their")}
DEFAULT_IDENTITY = {"clothes": "a plain black crew-neck sweatshirt", "background": "a plain light-grey wall", "glasses": "", "extra": "",
                    "skin": "", "groom": ""}

# 封面：样式参考最多几张；打码范围和封面搭子 face_blur.py 一样（脸框往外扩一点，一张脸横着最多 8 格马赛克）
MAX_STYLES = 4
BLUR_SIDE, BLUR_TOP, BLUR_BOTTOM, BLUR_BLOCKS = 0.15, 0.25, 0.10, 8
MASK_SCORE = 0.5


def die(message, code=1):
    print(message, file=sys.stderr)
    sys.exit(code)


# ---------- 人脸：找脸、摆正、比对（只在本机） ----------

class Faces:
    def __init__(self):
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        try:
            import cv2
            import numpy as np
        except ImportError:
            die("缺少运行库。请用 scripts/rp 启动（它会自动装好 opencv-python-headless、numpy、pillow）。")
        self.cv2, self.np = cv2, np
        buffers = []
        for name, digest in (DETECTOR, RECOGNIZER):
            path = MODELS_DIR / name
            if not path.exists():
                die(f"找不到模型文件：{path}")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                die(f"模型文件 {name} 和记录的指纹对不上，可能被改过或没下全。")
            buffers.append(np.frombuffer(data, dtype=np.uint8))
        empty = np.empty(0, dtype=np.uint8)
        try:  # 从内存建模型，技能装在带中文的路径下也能用
            self.det = cv2.FaceDetectorYN.create("onnx", buffers[0], empty, (320, 320), 0.6, 0.3, 50)
            self.rec = cv2.FaceRecognizerSF.create("onnx", buffers[1], empty)
        except Exception:
            self.det = cv2.FaceDetectorYN.create(str(MODELS_DIR / DETECTOR[0]), "", (320, 320), 0.6, 0.3, 50)
            self.rec = cv2.FaceRecognizerSF.create(str(MODELS_DIR / RECOGNIZER[0]), "")

    def detect(self, image):
        """image：PIL RGB。返回 (缩放后的 BGR 图, 缩放比例, 可信的脸列表)。"""
        cv2, np = self.cv2, self.np
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        scale = min(1.0, 1280 / max(bgr.shape[:2]))
        if scale < 1:
            bgr = cv2.resize(bgr, (int(bgr.shape[1] * scale), int(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, found = self.det.detect(bgr)
        faces = [] if found is None else [f for f in found if f[14] >= 0.6]
        good = [f for f in faces if f[14] >= 0.85] or faces   # 先挑把握高的，免得把手、杂物当成脸
        good.sort(key=lambda f: f[2] * f[3], reverse=True)
        return bgr, scale, good

    def describe(self, bgr, face):
        """返回 (128 个数字的特征, 清晰度, 鼻尖在两眼之间的位置：0.5 是正脸)。"""
        cv2, np = self.cv2, self.np
        aligned = self.rec.alignCrop(bgr, face)
        feature = self.rec.feature(aligned).copy().reshape(-1).astype(np.float64)
        sharp = float(cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        right_eye_x, left_eye_x, nose_x = float(face[4]), float(face[6]), float(face[8])
        span = left_eye_x - right_eye_x
        yaw = (nose_x - right_eye_x) / span if abs(span) > 1e-6 else 0.5
        return feature, sharp, yaw

    def similarity(self, a, b):
        np = self.np
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def load_image(path):
    from PIL import Image, ImageOps
    path = Path(path)
    try:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        if path.suffix.lower() in (".heic", ".heif") and platform.system() == "Darwin":
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "converted.jpg"
                done = subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", str(out)], capture_output=True)
                if done.returncode == 0 and out.exists():
                    with Image.open(out) as im:
                        return ImageOps.exif_transpose(im).convert("RGB")
        raise


def collect_photos(inputs):
    files, seen = [], set()
    for item in inputs:
        p = Path(item).expanduser()
        if p.is_dir():
            found = sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_SUFFIXES and not q.name.startswith("."))
        elif p.is_file():
            found = [p]
        else:
            print(f"找不到：{item}", file=sys.stderr)
            found = []
        for q in found:          # 同一个文件给了两次只算一次
            real = q.resolve()
            if real not in seen:
                seen.add(real)
                files.append(q)
    return files


def crop_box(image, face, scale):
    """按脸定出头和肩膀的竖框：脸宽约占三分之一，上面留出头发。返回原图坐标 (左, 上, 右, 下)。"""
    x, y, w, h = [float(v) / scale for v in face[:4]]
    W, H = image.size
    cw = w * 3.0
    ch = cw * 4 / 3
    left = max(0.0, x + w / 2 - cw / 2)
    top = max(0.0, y - 0.65 * h)
    right = min(float(W), left + cw)
    bottom = min(float(H), top + ch)
    left = max(0.0, right - cw)
    top = max(0.0, bottom - ch)
    return int(left), int(top), int(right), int(bottom)


def crop_reference(image, box):
    crop = image.crop(box)
    crop.thumbnail((1600, 1600))
    return crop


def mask_faces(faces, src, dst):
    """封面样式参考：在本机找到里面的脸、打上马赛克再存成 JPG。别人的脸不交给模型，也免得模型照着那张脸画。
    返回打了码的脸数。

    找脸不用 Faces.detect：那个是给认人用的，只留把握大的脸。这里宁可多打一块，也不放过一张脸，
    门槛和封面搭子 face_blur.py 一样用 0.5。"""
    from PIL import Image
    cv2, np = faces.cv2, faces.np
    image = load_image(src)
    image.thumbnail((2048, 2048))
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    scale = min(1.0, 1280 / max(bgr.shape[:2]))
    if scale < 1:
        bgr = cv2.resize(bgr, (int(bgr.shape[1] * scale), int(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    faces.det.setInputSize((bgr.shape[1], bgr.shape[0]))
    faces.det.setScoreThreshold(MASK_SCORE)
    try:
        _, found = faces.det.detect(bgr)
    finally:
        faces.det.setScoreThreshold(0.6)
    found = [] if found is None else [f for f in found if f[14] >= MASK_SCORE]
    count = 0
    for face in found:
        x, y, w, h = [float(v) / scale for v in face[:4]]
        left, top = max(0, int(x - BLUR_SIDE * w)), max(0, int(y - BLUR_TOP * h))
        right, bottom = min(image.width, int(x + w + BLUR_SIDE * w)), min(image.height, int(y + h + BLUR_BOTTOM * h))
        if right - left < 4 or bottom - top < 4:
            continue
        region = image.crop((left, top, right, bottom))
        small = region.resize((BLUR_BLOCKS, max(1, round(BLUR_BLOCKS * region.height / region.width))), Image.BILINEAR)
        image.paste(small.resize(region.size, Image.NEAREST), (left, top))
        count += 1
    image.save(dst, quality=93)
    return count


# ---------- 任务目录 ----------

def job_dir(arg, create=False):
    if arg:
        path = Path(arg).expanduser()
    else:
        path = Path.home() / "Pictures" / "real-portrait" / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if create:
        (path / "refs").mkdir(parents=True, exist_ok=True)
        (path / "out").mkdir(parents=True, exist_ok=True)
    elif not (path / "job.json").exists():
        die(f"{path} 里没有 job.json。先运行 check。")
    return path


def load_job(path):
    return json.loads((path / "job.json").read_text(encoding="utf-8"))


def save_job(path, job):
    tmp = path / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path / "job.json")


# ---------- check：出图前检查照片 ----------

def cmd_check(args):
    files = collect_photos(args.photos)
    if not files:
        die("没有找到照片。给我照片文件，或放着照片的文件夹。")
    faces = Faces()
    path = job_dir(args.job, create=True)
    for old in (path / "refs").glob("ref*.jpg"):
        old.unlink()
    photos, features = [], {}
    names = [f.name for f in files]
    for number, file in enumerate(files):
        label = file.name if names.count(file.name) == 1 else f"{file.parent.name}/{file.name}"
        entry = {"src": label, "ok": False, "problems": [], "_id": number}
        try:
            image = load_image(file)
        except Exception:
            heic = file.suffix.lower() in (".heic", ".heif")
            entry["problems"].append("这台电脑读不了苹果的 HEIC 格式，请先转成 JPG 或 PNG" if heic else "打不开这张图")
            photos.append(entry)
            continue
        bgr, scale, found = faces.detect(image)
        if not found:
            entry["problems"].append("没找到脸")
            photos.append(entry)
            continue
        face = found[0]
        feature, sharp, yaw = faces.describe(bgr, face)
        face_px = int(face[2] / scale)
        box = crop_box(image, face, scale)
        crowded = any(box[0] < (f[0] + f[2] / 2) / scale < box[2] and box[1] < (f[1] + f[3] / 2) / scale < box[3] for f in found[1:])
        entry.update(ok=True, face_px=face_px, sharp=round(sharp, 1), yaw=round(yaw, 3), people=len(found),
                     frontal=abs(yaw - 0.5) <= FRONTAL_TOL, blurry=sharp < SHARP_MIN, small=face_px < MIN_FACE_PX, crowded=crowded)
        if entry["small"]:
            entry["problems"].append(f"脸太小（宽约 {face_px} 像素）")
        if entry["blurry"]:
            entry["problems"].append("脸不够清楚")
        if crowded:
            entry["problems"].append("裁出来的图里还有别人")
        elif len(found) > 1:
            entry["problems"].append(f"照片里有 {len(found)} 张脸，用的是最大的那张")
        entry["_image"], entry["_box"] = image, box
        features[number] = feature
        photos.append(entry)

    def sim(a, b):
        return faces.similarity(features[a["_id"]], features[b["_id"]])

    usable = [p for p in photos if p["ok"] and not p["small"]]
    clean = [p for p in usable if not p["blurry"] and not p["crowded"]]
    pool = clean or usable            # 都不理想时只能先用着，下面会提醒
    pool.sort(key=lambda p: (min(p["face_px"], 600), -abs(p["yaw"] - 0.5)), reverse=True)
    chosen = pool[:MAX_REFS]
    frontal = sorted((p for p in pool if p["frontal"]), key=lambda p: abs(p["yaw"] - 0.5))
    if frontal and not any(p["frontal"] for p in chosen):
        chosen[-1] = frontal[0]

    blocking, advice = [], []
    if args.same_person:               # 用户已经确认这些都是本人
        pass
    elif len(chosen) >= 3:             # 三张以上：和谁都不像的那张先不用
        outliers = [p for p in chosen if max(sim(p, q) for q in chosen if q is not p) < SAME_PERSON]
        if len(outliers) == len(chosen):
            blocking.append("这几张照片互相都不像同一个人。请确认都是本人的照片，或者换照片。")
        else:
            for p in outliers:
                chosen.remove(p)
                p["outlier"] = True
                p["problems"].append("和其他几张不像同一个人")
                advice.append(f"{p['src']} 和其他几张不像同一个人，先没用它。如果它才是本人，请说一声。")
    elif len(chosen) == 2 and sim(chosen[0], chosen[1]) < SAME_PERSON:
        blocking.append(f"{chosen[0]['src']} 和 {chosen[1]['src']} 不像同一个人。请确认哪张是本人，或者换照片。")
    if not args.same_person and not blocking and len(chosen) >= 3:   # 比如两个人各两张：每张都有“同伴”，但整体不是一个人
        low = min(((sim(a, b), a, b) for i, a in enumerate(chosen) for b in chosen[i + 1:]), key=lambda item: item[0])
        if low[0] < SAME_PERSON:
            blocking.append(f"{low[1]['src']} 和 {low[2]['src']} 不像同一个人，这些照片里可能不止一个人。请只留本人的照片；"
                            "确认都是本人，就加上 --same-person 重新运行。")

    chosen.sort(key=lambda p: abs(p["yaw"] - 0.5))   # 最正的放第一张
    for i, p in enumerate(chosen, 1):
        p["ref"] = f"refs/ref{i}.jpg"
        crop_reference(p["_image"], p["_box"]).save(path / p["ref"], quality=93)
    pairs = [[a["src"], b["src"], round(sim(a, b), 3)] for i, a in enumerate(chosen) for b in chosen[i + 1:]]

    if not chosen:
        blocking.append("这些照片里没有一张能用。请给一张脸清楚、只有本人的正面照片。")
    else:
        if not any(p["frontal"] for p in chosen):
            advice.append("没有一张正脸。请补一张正对镜头的照片，证件照也行。")
        if all(p["blurry"] for p in chosen):
            advice.append("照片都不够清楚。请补一张清楚的，白天靠窗拍、不开美颜就可以。")
        if all(p["crowded"] for p in chosen):
            advice.append("照片里都有别人。请补一张只有本人的。")
        if len(chosen) == 1:
            advice.append("只有 1 张能用，像不像全靠它。最好再给两三张不同角度的。")
        if pairs and not blocking and min(s for _, _, s in pairs) < LOOKS_LIKE:
            a, b, low = min(pairs, key=lambda item: item[2])
            advice.append(f"参考照片之间差别比较大（{a} 和 {b} 的相似度只有 {low:.2f}），像是不同时期或不同打扮拍的。"
                          "出图可能在几种样子之间摇摆。想要现在的样子，就只留近期的照片，重新检查一次。")
    for p in photos:
        for key in ("_image", "_box", "_id"):
            p.pop(key, None)

    old = load_job(path) if (path / "job.json").exists() else {}
    job = {"created": old.get("created") or datetime.datetime.now().isoformat(timespec="seconds"),
           "photos": photos, "pairs": pairs, "blocking": blocking, "advice": advice,
           "identity": old.get("identity", {}), "ref_urls": {}, "tasks": old.get("tasks", []), "covers": old.get("covers", {})}
    save_job(path, job)

    print(f"任务目录：{path}")
    for p in photos:
        if not p["ok"]:
            print(f"  ✗ {p['src']}：{'；'.join(p['problems'])}")
            continue
        mark = "用作参考" if p.get("ref") else "没用上"
        facing = "正脸" if p["frontal"] else "侧着"
        note = f"（{'；'.join(p['problems'])}）" if p["problems"] else ""
        print(f"  {'✓' if p.get('ref') else '–'} {p['src']}：{mark}，脸宽 {p['face_px']} 像素，{facing}{note}" + (f" → {p['ref']}" if p.get("ref") else ""))
    for a, b, s in pairs:
        print(f"  相似度 {s:.2f}：{a} 和 {b}" + ("（几乎是同一张）" if s > 0.85 else ""))
    if blocking:
        print("必须先解决：")
        for line in blocking:
            print(f"  · {line}")
    if advice:
        print("建议跟用户说：")
        for line in advice:
            print(f"  · {line}")
    if blocking:
        return 2
    if not advice:
        print("照片够用。")
    print("下一步：看一眼 refs/ 里裁出来的图，再运行 identity。")
    return 0


# ---------- identity：这个人的固定描述 ----------

def cmd_identity(args):
    path = job_dir(args.job)
    job = load_job(path)
    ident = dict(DEFAULT_IDENTITY, **job.get("identity", {}))
    for key in ("who", "pronoun", "hair", "glasses", "clothes", "background", "extra", "skin", "groom"):
        value = getattr(args, key)
        if value is not None:
            ident[key] = value.strip()
    missing = [k for k in ("who", "pronoun", "hair") if not ident.get(k)]
    if missing:
        die("还缺：" + "、".join(missing) + "。例：--who \"a young Chinese man\" --pronoun he --hair \"black, short and tidy\"")
    if ident["pronoun"] not in PRONOUNS:
        die("--pronoun 只能是 he、she 或 they")
    job["identity"] = ident
    save_job(path, job)
    print("已记下：" + json.dumps(ident, ensure_ascii=False))
    print("示例提示词（头像）：\n" + build_prompt(ident, "头像", len(job_refs(job))))
    return 0


def job_refs(job):
    return [p["ref"] for p in job.get("photos", []) if p.get("ref")]


def build_prompt(ident, scene, n_refs, custom=None):
    he, him, his = PRONOUNS[ident["pronoun"]]
    who = ident["who"].strip()
    who_full = f"{who[0].upper()}{who[1:]} in {ident['clothes']}"
    kind, sentence = ("half", "{Who} " + custom.strip().rstrip(".") + ".") if custom else SCENES[scene]
    words = {"Who": who_full, "bg": ident["background"], "he": he, "him": him, "his": his}
    first = sentence.format(**words) if not custom else "{Who} ".format(**words) + custom.strip().rstrip(".").format(he=he, him=him, his=his) + "."
    if kind == "head":
        frame = f"Head-and-shoulders shot, {his} face in the centre of the frame with even space around {his} head."
    else:
        frame = (f"Half-body shot from the waist up against {ident['background']}, {him} in the centre with empty space above {his} head "
                 f"and around {him}; both hands fully inside the frame.")
    camera = f"Shot with a 50mm lens on a full-frame camera at eye level, lit only by soft daylight from a window on {his} left."
    skin = (ident.get("skin") or "").strip() or (f"{his.capitalize()} skin shows visible pores, fine lines and slight unevenness in tone; "
                                                 f"a few stray hairs; natural creases in {his} clothes.")
    hair = f"{his.capitalize()} hair is {ident['hair'].rstrip('.')}; follow this description even where the reference photos show it differently."
    glasses = ident.get("glasses", "").strip()
    glasses_part = (f" - and keep {his} {glasses}, with no glare or coloured reflections on the lenses"
                    if glasses and glasses.lower() != "none" else f"; {he} does not wear glasses")
    refs = "the reference photo, which is a real photo" if n_refs == 1 else f"the {n_refs} reference photos, which are real photos"
    extra = (ident.get("extra", "").strip().rstrip(".") + ". ") if ident.get("extra", "").strip() else ""
    identity = (f"{he.capitalize()} is the same person as in {refs} of {him}. Keep {his} face exactly as it is in the reference - "
                f"face shape and width, jawline, eyes, eyebrows, nose, mouth, ears and hairline{glasses_part}. "
                f"Do not make {his} face thinner or rounder, and do not redesign {him}. {extra}"
                f"Only {his} expression and pose change, as described above. "
                f"Do not copy the backgrounds, clothes, accessories or lighting of the reference photos.")
    clean = "The photo fills the whole frame: no borders, no film edges, no watermark, no text or numbers anywhere."
    groom = (ident.get("groom") or "").strip().rstrip(".").strip()
    if groom:   # 用户要求轻度修饰（比如刮掉胡茬）：只修这一处，仍然不许磨成塑料皮
        ending = (f"{groom}. Everything else about {his} face stays the same. "
                  f"Keep natural skin texture: no heavy retouching, no beauty filter, no plastic or airbrushed skin. "
                  "Avoid cinematic lighting, dramatic contrast and colour grading.")
    else:
        ending = ("Do not over-beautify: no retouching, no beauty filter, no smooth skin. "
                  "Avoid cinematic lighting, dramatic contrast and colour grading.")
    return f"This is a real photograph. {first}\n{frame} {camera}\n{skin}\n{hair}\n{identity}\n{clean}\n{ending}"


def build_cover_prompt(ident, n_styles, n_refs, masked, look, scene, title, above="", below="", clothes=""):
    """封面：照样式参考的风格，给新主题做一张带标题的封面。图的顺序：先样式参考，后本人参考照。"""
    he, him, his = PRONOUNS[ident["pronoun"]]
    plural = ident["pronoun"] == "they"
    is_, wears, does = ("are", "wear", "do") if plural else ("is", "wears", "does")
    who = ident["who"].strip()
    first_ref, last_ref = n_styles + 1, n_styles + n_refs
    styles = "Image 1 is a cover" if n_styles == 1 else f"Images 1-{n_styles} are covers"
    refs = f"image {first_ref} is a real photo" if n_refs == 1 else f"images {first_ref}-{last_ref} are real photos"
    refs_short = f"image {first_ref}" if n_refs == 1 else f"images {first_ref}-{last_ref}"
    hidden = " Faces in them are pixelated only to hide who those people are." if masked else ""
    look = look.strip().rstrip(".") or ("their title lettering, colour palette, composition, kind of scene, lighting and decorations")
    lines = []
    if above:
        lines.append(f"- a short smaller line just above the headline: 「{above}」")
    lines.append(f"- the headline, the biggest and boldest thing on the cover: 「{title}」")
    if below:
        lines.append(f"- a line just below the headline, as part of the same title block: 「{below}」")
    glasses = ident.get("glasses", "").strip()
    glasses_part = (f" - and keep {his} {glasses}, with no glare or coloured reflections on the lenses"
                    if glasses and glasses.lower() != "none" else f"; {he} {does} not wear glasses")
    extra = (ident.get("extra", "").strip().rstrip(".") + ". ") if ident.get("extra", "").strip() else ""
    wear = (clothes or ident.get("clothes") or DEFAULT_IDENTITY["clothes"]).strip().rstrip(".")
    groom = (ident.get("groom") or "").strip().rstrip(".").strip()
    finish = (f"{groom}. Everything else about {his} face stays the same. " if groom else "")
    skin = (ident.get("skin") or "").strip()   # identity --skin 改写过肤质的，封面也照用
    finish += skin if skin else f"{his.capitalize()} skin looks natural, with real texture: not plastic, waxy or airbrushed."
    return (
        f"{styles} made by other creators, used only as style references.{hidden} "
        f"{refs[0].upper()}{refs[1:]} of {who}, the person who must appear on the new cover.\n"
        f"Make a new vertical 3:4 cover for a different topic, in the same visual style as the style references. "
        f"Take from them {look}. Do not copy their specific scenes, props, people or words.\n"
        f"Scene: {scene.strip()}\n"
        f"Text on the cover. Write exactly these, character for character, with nothing added, missing or changed. "
        f"Keep all of it together in one title block, placed the way the style references place their titles, well inside the frame, "
        f"never touching the edges and never covered by the person or the props:\n" + "\n".join(lines) + "\n"
        f"No other text, letters or numbers anywhere on the cover. No watermark, no logo, no account name, no app icons. "
        f"If the style references contain app interface elements, such as a round play button, do not draw them.\n"
        f"The person: {he} {is_} the same person as in {refs_short}, which {'is a real photo' if n_refs == 1 else 'are real photos'} of {him}. "
        f"Keep {his} face exactly as it is in {'that photo' if n_refs == 1 else 'those photos'} - face shape and width, jawline, eyes, eyebrows, nose, "
        f"mouth, ears and hairline{glasses_part}. Do not make {his} face thinner or rounder, and do not redesign {him}. {extra}"
        f"{his.capitalize()} face is turned toward the camera and seen from the front, as in {his} photos. "
        f"Do not use the face, hair or body of anyone in the style references. {he.capitalize()} {wears} {wear}. "
        f"Do not copy the backgrounds, clothes, accessories or lighting of {refs_short}.\n"
        f"{his.capitalize()} hair is {ident['hair'].rstrip('.')}; follow this description even where {his} photos show it differently.\n"
        f"{finish}\n"
        f"No mosaic or pixelation anywhere on the new cover."
    )


# ---------- EVOLINK 接口 ----------

def api_key():
    key = os.environ.get("EVOLINK_API_KEY", "").strip()
    if not key:
        env_file = Path.home() / ".config" / "real-portrait" / "env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("EVOLINK_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        die("没有找到 EVOLINK 的钥匙。到 https://evolink.ai 注册并创建 API Key，然后设环境变量 EVOLINK_API_KEY，"
            "或写进 ~/.config/real-portrait/env（一行：EVOLINK_API_KEY=你的钥匙）。", 3)
    return key


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """带钥匙的请求不跟着跳转走，免得把钥匙带到别的网站。"""
    def redirect_request(self, *args, **kwargs):
        return None


class _HttpOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """不带钥匙的下载可以跟着跳转，但只跳到 http 或 https。"""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith(("https://", "http://")):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_PLAIN = urllib.request.build_opener(_HttpOnlyRedirect)
_NO_REDIRECT = urllib.request.build_opener(_NoRedirect)
MAX_DOWNLOAD = 60 * 1024 * 1024


def fetch(method, url, body=None, headers=None, tries=4, timeout=120):
    """返回 (状态码, 解析后的 JSON 或原始字节)。

    POST 只在“请求还没发出去”时重试，免得重复下单：urllib 把连接和发送阶段的错误包成 URLError，
    等回复阶段的错误原样抛出（OSError），后者一律不重试。
    """
    if not url.lower().startswith(("https://", "http://")):
        return 0, {"message": "网址不是 http 或 https"}
    headers = dict(headers or {})
    headers.setdefault("User-Agent", "real-portrait-skill")
    opener = _NO_REDIRECT if "Authorization" in headers else _PLAIN
    for attempt in range(tries):
        request = urllib.request.Request(url, method=method, data=body, headers=headers)
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(MAX_DOWNLOAD + 1)
                if len(raw) > MAX_DOWNLOAD:
                    return 0, {"message": "返回的内容太大"}
                kind = response.headers.get("Content-Type", "")
                return response.status, (json.loads(raw) if "json" in kind else raw)
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                return error.code, json.loads(raw)
            except Exception:
                return error.code, {"message": raw.decode("utf-8", "replace")[:300]}
        except urllib.error.URLError as error:
            not_sent = isinstance(error.reason, (ssl.SSLError, ConnectionRefusedError))
            if (method == "GET" or not_sent) and attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
                continue
            return 0, {"message": f"网络错误：{error.reason!r}"}
        except (TimeoutError, OSError, http.client.HTTPException, ValueError) as error:
            # 走到这里时请求多半已经发出去了（回复没收全或收坏了），所以 POST 不重试
            if method == "GET" and attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
                continue
            return 0, {"message": f"网络错误：{error!r}"}
    return 0, {"message": "网络错误"}


def api(method, path, payload=None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    return fetch(method, API_BASE + path, body, {"Authorization": "Bearer " + api_key(), "Content-Type": "application/json"})


def explain(status, data):
    text = json.dumps(data, ensure_ascii=False)[:300] if not isinstance(data, bytes) else ""
    if status == 401:
        return "钥匙无效（401）。检查 EVOLINK_API_KEY。"
    if status in (402, 403) or "insufficient" in text.lower() or "quota" in text.lower():
        return f"余额不足或没有权限（{status}）。到 EVOLINK 后台充值后再试。{text}"
    if status == 429:
        return "请求太频繁（429）。等一会儿再试。"
    if status == 0:
        return f"网络没连上。{text} 如果是出图请求，这一张有可能已经提交并扣费，请到 EVOLINK 后台的任务记录里核对。"
    return f"接口返回 {status}：{text}"


def balance():
    status, data = api("GET", "/v1/credits")
    try:
        return float(data["data"]["user"]["remaining_credits"]) if status == 200 else None
    except Exception:
        return None


def upload(file):
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="upload_path"\r\n\r\nreal-portrait\r\n'.encode(),
             f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{uuid.uuid4().hex}.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'.encode(),
             Path(file).read_bytes(), f"\r\n--{boundary}--\r\n".encode()]
    status, data = fetch("POST", UPLOAD_URL, b"".join(parts),
                        {"Authorization": "Bearer " + api_key(), "Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=180)
    if status != 200 or not isinstance(data, dict) or not data.get("success"):
        die("参考图上传失败：" + explain(status, data), 4)
    return data["data"]["file_url"]


# ---------- shoot：报价、出图、打分 ----------

def parse_scenes(args):
    wanted = []
    if args.test:
        wanted.append(("头像", 2, None))
    for item in (args.scenes or "").replace("，", ",").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, count = item.replace("：", ":").partition(":")
        name = name.strip()
        if name not in SCENES:
            die(f"没有“{name}”这个表情。可选：{'、'.join(SCENES)}。别的动作用 --custom \"名字=英文描述\"。")
        try:
            count = int(count.strip() or 1)
        except ValueError:
            count = 0
        if not 1 <= count <= 10:
            die(f"“{item}”的张数要写 1 到 10 的整数，例：头像:2")
        wanted.append((name, count, None))
    for item in args.custom or []:
        name, sep, text = item.partition("=")
        if not sep or not text.strip():
            die("--custom 的写法：\"名字=英文描述\"，例：\"看手机=looks down at the phone in {his} hand and smiles\"")
        try:
            text.format(he="", him="", his="")
        except (KeyError, IndexError, ValueError):
            die("--custom 的英文描述里，花括号只能写 {he}、{him}、{his}。")
        name = name.strip()
        if not name or len(name) > 20 or not all(ch.isalnum() or ch in "-_" for ch in name) or name in SCENES:
            die("--custom 的名字只能用字母、数字、汉字、- 和 _，不超过 20 个字，也不能和内置的表情同名。")
        wanted.append((name, 1, text.strip()))
    if not wanted:
        die("要出什么？用 --test 试拍 2 张头像，或 --scenes 头像:2,指上方,大笑")
    return wanted


def score_file(faces, file, ref_features):
    try:
        bgr, _, found = faces.detect(load_image(file))
    except Exception:
        return None
    if not found:
        return None
    feature, _, _ = faces.describe(bgr, found[0])
    sims = [faces.similarity(feature, ref) for ref in ref_features]
    return round(sum(sims) / len(sims), 3)


def label_of(score):
    if score is None:
        return "没找到脸，没法比"
    if score < SAME_PERSON:
        return "不像"
    return "像" if round(score, 2) >= LOOKS_LIKE else "可能不太像"


def reference_features(faces, path, job):
    features = []
    for ref in job_refs(job):
        bgr, _, found = faces.detect(load_image(path / ref))
        if found:
            features.append(faces.describe(bgr, found[0])[0])
    if not features:
        die("参考图里找不到脸。重新运行 check。")
    return features


def submit(path, job, ident, name, custom, urls, retry_of=None):
    index = 1 + sum(1 for t in job["tasks"] if t["scene"] == name)
    payload = {"model": MODEL, "size": "3:4", "resolution": "2K", "quality": "xhigh",
               "prompt": build_prompt(ident, name, len(urls), custom), "image_urls": urls}
    status, data = api("POST", "/v1/images/generations", payload)
    task_id = data.get("id") if isinstance(data, dict) else None
    task = {"scene": name, "index": index, "custom": custom, "task": task_id, "t0": time.time(), "retry_of": retry_of,
            "status": "submitted" if task_id else "submit_failed", "error": None if task_id else explain(status, data),
            "http": status}
    job["tasks"].append(task)
    save_job(path, job)
    print(f"  已提交 {name}-{index}" if task_id else f"  提交失败 {name}-{index}：{task['error']}")
    return task


def image_is_whole(raw):
    """下载到的内容要能被完整解码成图片，没下全的不算。"""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
        return True
    except Exception:
        return False


def download(path, task):
    """把出好的图存到 out/。失败就记成 download_failed，下次运行 shoot 会接着下，不会重新出图。"""
    url = task["url"]
    suffix = Path(url.split("?")[0]).suffix or ".png"
    name = f"{task['scene']}-{task['index']}{suffix}"
    code, raw = fetch("GET", url, headers={"User-Agent": "Mozilla/5.0"}, timeout=180)
    if code == 200 and isinstance(raw, bytes) and image_is_whole(raw):
        (path / "out" / name).write_bytes(raw)
        task["file"], task["status"], task["error"] = f"out/{name}", "completed", None
        print(f"  出好 {name}（{task.get('credits') or 0:.1f} 积分）")
    else:
        task["status"], task["error"] = "download_failed", "图片已经出好并扣费，但下载失败。再运行一次 shoot --resume 会接着下载。"
        print(f"  {name} {task['error']}")


def wait_tasks(path, job, limit=1200):
    deadline = time.time() + limit
    for task in job["tasks"]:           # 上次已经出好、只是没下载下来的：重新查一次任务拿最新地址
        if task["status"] == "download_failed" and task.get("task"):
            task["status"] = "processing"
    while True:
        pending = [t for t in job["tasks"] if t["status"] in PENDING and t.get("task")]
        for task in pending:
            status, data = api("GET", f"/v1/tasks/{task['task']}")
            state = data.get("status") if isinstance(data, dict) else None
            if status in (401, 403, 404):
                save_job(path, job)
                print(f"  查不到任务（{status}）。检查钥匙是不是出图时用的那一把。任务还记着，修好后运行 shoot --resume 接着等。")
                return False
            elif state == "completed":
                results = data.get("results") or []
                usage = data.get("usage") or {}
                task["credits"] = float(usage.get("credits_used") or usage.get("credits") or 0)
                task["seconds"] = round(time.time() - task["t0"])
                if not results:
                    task["status"], task["error"] = "failed", "任务完成了但没有返回图片"
                    continue
                task["url"] = results[0]
                download(path, task)
            elif state in ("failed", "cancelled", "canceled", "error", "rejected", "expired", "timeout"):
                task["status"] = "failed"
                task["error"] = json.dumps(data.get("error") or data, ensure_ascii=False)[:300]
                print(f"  没出成 {task['scene']}-{task['index']}：{task['error']}")
            elif state:
                task["status"] = state if state in PENDING else "processing"
        save_job(path, job)
        if not [t for t in job["tasks"] if t["status"] in PENDING and t.get("task")]:
            return True
        if time.time() > deadline:
            print("  等了 20 分钟还有没出完的。稍后再运行一次 shoot --resume 接着等，不会重复扣费。")
            return False
        time.sleep(10)


def cmd_shoot(args):
    path = job_dir(args.job)
    job = load_job(path)
    if job.get("blocking"):
        die("照片的问题还没解决：" + "；".join(job["blocking"]) + " 换好照片后重新运行 check。", 2)
    ident = job.get("identity") or {}
    if not ident.get("who"):
        die("还没记下这个人的描述。先运行 identity。")
    refs = [ref for ref in job_refs(job) if (path / ref).exists()]
    if not refs:
        die("没有参考图。先运行 check。")
    spent_before = sum(t.get("credits") or 0 for t in job["tasks"])

    if args.resume:
        wanted, total = [], 0
    else:
        wanted = parse_scenes(args)
        total = sum(count for _, count, _ in wanted)
    estimate = total * CREDITS_PER_IMAGE
    if args.budget is not None and not (args.budget == args.budget and 0 < args.budget < 1e6):
        die("--budget 要写一个正数（积分）。", 6)
    budget = args.budget if args.budget is not None else estimate * 1.5
    if args.budget is not None and estimate > args.budget:
        die(f"这次要出 {total} 张，预计 {estimate:.0f} 积分，超过了给的上限 {args.budget:.0f} 积分。减少张数，或调高 --budget。", 6)

    if not args.resume and not args.confirm:
        print(f"报价：{total} 张，预计 {estimate:.0f} 积分，约 {estimate / 10:.1f} 元（按每张 {CREDITS_PER_IMAGE:.0f} 积分估）。")
        print("  " + "、".join(f"{name}×{count}" for name, count, _ in wanted))
        print(f"  相似度低于 {SAME_PERSON} 的会自动重出一次，这次最多花 {budget:.0f} 积分。")
        print(f"  这个任务已经花了 {spent_before:.1f} 积分。")
        print("用户同意后，同一条命令加上 --confirm 再运行。")
        return 0

    key_ok = api_key()  # 没有钥匙会在这里停下
    del key_ok
    if total:
        left = balance()
        if left is not None and left < estimate:
            die(f"EVOLINK 余额 {left:.0f} 积分，不够这次的 {estimate:.0f} 积分。充值后再试。", 5)
        marks = {ref: hashlib.sha256((path / ref).read_bytes()).hexdigest() for ref in refs}
        if job.get("ref_marks") != marks or set(job.get("ref_urls") or {}) != set(refs):
            print(f"上传 {len(refs)} 张参考图到 EVOLINK……")
            job["ref_urls"] = {ref: upload(path / ref) for ref in refs}
            job["ref_marks"] = marks
            save_job(path, job)
        urls = [job["ref_urls"][ref] for ref in refs]
        new_tasks, stop = [], False
        for name, count, custom in wanted:
            for _ in range(count):
                if stop:
                    break
                task = submit(path, job, ident, name, custom, urls)
                new_tasks.append(task)
                if task["status"] == "submit_failed" and task.get("http") in (0, 401, 402, 403):
                    print("  钥匙、余额或网络有问题，后面的先不提交了。")
                    stop = True
    else:
        urls = [job["ref_urls"][ref] for ref in refs] if job.get("ref_urls") else []
        new_tasks = [t for t in job["tasks"] if t["status"] in PENDING or t["status"] == "download_failed"]

    wait_tasks(path, job)
    faces = Faces()
    ref_features = reference_features(faces, path, job)

    def score_all():
        for task in job["tasks"]:
            if task["status"] == "completed" and "score" not in task:
                task["score"] = score_file(faces, path / task["file"], ref_features)
                task["label"] = label_of(task["score"])
        save_job(path, job)

    score_all()

    def committed():   # 这次已经占用的积分：结算了的按实际，还在出的按估价
        return sum((t.get("credits") or CREDITS_PER_IMAGE) for t in new_tasks
                   if t["status"] in ("completed", "download_failed") or t["status"] in PENDING)

    spent_now = committed()
    redo = [] if args.resume else [t for t in new_tasks if t.get("status") == "completed" and t.get("score") is not None
                                   and t["score"] < SAME_PERSON and not t.get("retry_of")]
    resubmitted = False
    for task in redo:
        if not urls or spent_now + CREDITS_PER_IMAGE > budget:
            print(f"  {task['scene']}-{task['index']} 不像（{task['score']:.2f}），但再出会超过这次的上限，没有重出。")
            continue
        print(f"  {task['scene']}-{task['index']} 不像（{task['score']:.2f}），自动重出一次。")
        new_tasks.append(submit(path, job, ident, task["scene"], task.get("custom"), urls, retry_of=f"{task['scene']}-{task['index']}"))
        spent_now += CREDITS_PER_IMAGE
        resubmitted = True
    if resubmitted:
        wait_tasks(path, job)
        score_all()

    write_page(path, job)
    spent_total = sum(t.get("credits") or 0 for t in job["tasks"])
    print("结果：")
    for task in job["tasks"]:
        if task["status"] == "completed":
            score = "—" if task["score"] is None else f"{task['score']:.2f}"
            print(f"  {task['file']}  相似度 {score}  {task['label']}")
        elif task["status"] in PENDING:
            print(f"  {task['scene']}-{task['index']}  还没出完，稍后运行 shoot --resume 接着等")
        else:
            print(f"  {task['scene']}-{task['index']}  没出成：{task.get('error')}")
    print(f"这次花了 {spent_total - spent_before:.1f} 积分，这个任务累计 {spent_total:.1f} 积分（约 {spent_total / 10:.1f} 元）。")
    done = [t for t in new_tasks if t["status"] == "completed" and t.get("score") is not None]
    if done and all(t["score"] < SAME_PERSON for t in done):
        print("这几张都不像。先别再出，回头看参考照片：有没有清楚的正脸，是不是本人近期的样子。")
    print(f"看图页：{path / 'index.html'}")
    return 0 if all(t["status"] == "completed" for t in new_tasks) else 7


# ---------- cover：照样式参考做封面 ----------

def submit_cover(path, job, name, urls, retry_of=None):
    scene = f"封面-{name}"
    info = job["covers"][name]
    index = 1 + sum(1 for t in job["tasks"] if t["scene"] == scene)
    payload = {"model": MODEL, "size": "3:4", "resolution": "2K", "quality": "xhigh", "prompt": info["prompt"], "image_urls": urls}
    status, data = api("POST", "/v1/images/generations", payload)
    task_id = data.get("id") if isinstance(data, dict) else None
    task = {"scene": scene, "kind": "cover", "index": index, "custom": info["label"], "task": task_id, "t0": time.time(),
            "retry_of": retry_of, "status": "submitted" if task_id else "submit_failed",
            "error": None if task_id else explain(status, data), "http": status}
    job["tasks"].append(task)
    save_job(path, job)
    print(f"  已提交 {scene}-{index}" if task_id else f"  提交失败 {scene}-{index}：{task['error']}")
    return task


def is_cover(task):
    return task.get("kind") == "cover" or task["scene"].startswith("封面-")


STOP_HTTP = (0, 401, 402, 403)   # 网络断了、钥匙无效、余额不足、没权限：后面的都别再提交


def cmd_cover(args):
    path = job_dir(args.job)
    job = load_job(path)
    if job.get("blocking"):
        die("照片的问题还没解决：" + "；".join(job["blocking"]) + " 换好照片后重新运行 check。", 2)
    ident = job.get("identity") or {}
    if not ident.get("who") or ident.get("pronoun") not in PRONOUNS or not ident.get("hair"):
        die("还没记全这个人的描述（who、pronoun、hair）。先运行 identity。")
    refs = [ref for ref in job_refs(job) if (path / ref).exists()]
    if not refs:
        die("没有参考图。先运行 check。")
    name_given = args.name is not None
    name = (args.name or "封面").strip()
    if not name or len(name) > 20 or not all(ch.isalnum() or ch in "-_" for ch in name):
        die("--name 只能用字母、数字、汉字、- 和 _，不超过 20 个字。")
    job.setdefault("covers", {})
    spent_before = sum(t.get("credits") or 0 for t in job["tasks"])
    scene = f"封面-{name}"

    if args.resume:
        new_tasks = [t for t in job["tasks"] if is_cover(t) and (not name_given or t["scene"] == scene)
                     and (t["status"] in PENDING or t["status"] == "download_failed")]
        if not new_tasks:
            print("没有要接着等的封面。" + (f"（“{name}”这一组都已经出完或没出成）" if name_given else ""))
            return 0
        estimate, total = 0.0, 0
    else:
        same = [t for t in job["tasks"] if t["scene"] == scene]
        if any(t["status"] in PENDING or t["status"] == "download_failed" for t in same):
            die(f"“{name}”这一组上次还没出完。先运行 cover --job {path} --name {name} --resume 接着等，不会再扣费。", 8)
        if any(t["status"] == "completed" for t in same):
            die(f"“{name}”这个名字已经出过封面了。要再出一张，换一个 --name（比如 {name}-2），免得盖掉上次的记录。", 8)
        styles = [Path(s).expanduser() for s in args.styles or []]
        if not 1 <= len(styles) <= MAX_STYLES:
            die(f"--styles 要给 1 到 {MAX_STYLES} 张喜欢的封面。")
        missing = [str(s) for s in styles if not s.is_file()]
        if missing:
            die("找不到样式参考：" + "、".join(missing))
        title = (args.title or "").strip()
        if not title or not (args.scene or "").strip():
            die("要给 --title 大标题和 --scene 画面描述（英文）。")
        if not 1 <= args.n <= 4:
            die("--n 只能是 1 到 4。")
        faces = Faces()
        (path / "styles").mkdir(exist_ok=True)
        style_files, per_style = [], []
        for i, src in enumerate(styles, 1):
            dst = path / "styles" / f"{name}-{i}.jpg"
            try:
                per_style.append(mask_faces(faces, src, dst))
            except Exception as error:
                die(f"处理这张样式参考时出错（{src}）：{error!r}。没有上传任何东西。")
            style_files.append(f"styles/{name}-{i}.jpg")
        masked = sum(per_style)
        above, below = (args.above or "").strip(), (args.below or "").strip()
        prompt = build_cover_prompt(ident, len(style_files), len(refs), masked > 0, args.look or "", args.scene,
                                    title, above, below, (args.clothes or "").strip())
        label = "／".join(x for x in (above, title, below) if x)
        job["covers"][name] = {"styles": style_files, "masked": masked, "per_style": per_style, "prompt": prompt, "label": label}
        save_job(path, job)
        (path / "styles" / f"{name}-提示词.txt").write_text(prompt, encoding="utf-8")
        total = args.n
        estimate = total * CREDITS_PER_IMAGE

    if args.budget is not None and not (args.budget == args.budget and 0 < args.budget < 1e6):
        die("--budget 要写一个正数（积分）。", 6)
    # 封面默认只出 1 张，1.5 倍不够自动重出一次，所以默认上限至少多留一张的钱
    budget = args.budget if args.budget is not None else max(estimate * 1.5, estimate + CREDITS_PER_IMAGE)
    if args.budget is not None and estimate > args.budget:
        die(f"这次要出 {total} 张，预计 {estimate:.0f} 积分，超过了给的上限 {args.budget:.0f} 积分。减少张数，或调高 --budget。", 6)

    def no_face_note(info):
        empty = [str(i) for i, n in enumerate(info.get("per_style") or [], 1) if n == 0]
        if empty:
            print(f"  注意：第 {'、'.join(empty)} 张样式参考里没找到脸。画面里要是有人，他的脸没被打码；"
                  f"先打开 styles/ 看一眼，要遮就遮原图再重新报价（别直接改 styles/ 里的图，加 --confirm 时会按原图重新打码）。")

    if not args.resume and not args.confirm:
        info = job["covers"][name]
        print(f"样式参考 {len(info['styles'])} 张，里面的 {info['masked']} 张脸已在本机打码（存在 styles/）。")
        no_face_note(info)
        print(f"封面上的字：{info['label']}")
        print(f"提示词全文：{path / 'styles' / (name + '-提示词.txt')}")
        print(f"报价：{total} 张封面，预计 {estimate:.0f} 积分，约 {estimate / 10:.1f} 元（按每张 {CREDITS_PER_IMAGE:.0f} 积分估）。")
        print(f"  相似度低于 {SAME_PERSON} 的会自动重出一次，这次最多花 {budget:.0f} 积分。")
        print(f"  这个任务已经花了 {spent_before:.1f} 积分。")
        print("用户同意后，同一条命令加上 --confirm 再运行。")
        return 0

    api_key()  # 没有钥匙会在这里停下
    urls, stopped = [], False
    if total:
        left = balance()
        if left is not None and left < estimate:
            die(f"EVOLINK 余额 {left:.0f} 积分，不够这次的 {estimate:.0f} 积分。充值后再试。", 5)
        marks = {ref: hashlib.sha256((path / ref).read_bytes()).hexdigest() for ref in refs}
        if job.get("ref_marks") != marks or set(job.get("ref_urls") or {}) != set(refs):
            print(f"上传 {len(refs)} 张参考图到 EVOLINK……")
            job["ref_urls"] = {ref: upload(path / ref) for ref in refs}
            job["ref_marks"] = marks
            save_job(path, job)
        info = job["covers"][name]
        print(f"上传 {len(info['styles'])} 张样式参考（找到的 {info['masked']} 张脸已打码）……")
        no_face_note(info)
        info["urls"] = [upload(path / s) for s in info["styles"]]
        save_job(path, job)
        urls = info["urls"] + [job["ref_urls"][ref] for ref in refs]
        new_tasks = []
        for _ in range(total):
            task = submit_cover(path, job, name, urls)
            new_tasks.append(task)
            if task["status"] == "submit_failed" and task.get("http") in STOP_HTTP:
                print("  钥匙、余额或网络有问题，后面的先不提交了，也不自动重出。")
                stopped = True
                break

    wait_tasks(path, job)
    faces = Faces()
    ref_features = reference_features(faces, path, job)

    def score_all():
        for task in job["tasks"]:
            if task["status"] == "completed" and "score" not in task:
                task["score"] = score_file(faces, path / task["file"], ref_features)
                task["label"] = label_of(task["score"])
        save_job(path, job)

    score_all()
    spent_now = sum((t.get("credits") or CREDITS_PER_IMAGE) for t in new_tasks
                    if t["status"] in ("completed", "download_failed") or t["status"] in PENDING)
    redo = [] if args.resume or stopped else [t for t in new_tasks if t.get("status") == "completed" and t.get("score") is not None
                                              and t["score"] < SAME_PERSON and not t.get("retry_of")]
    resubmitted = False
    for task in redo:
        if not urls or spent_now + CREDITS_PER_IMAGE > budget:
            print(f"  {task['scene']}-{task['index']} 不像（{task['score']:.2f}），但再出会超过这次的上限，没有重出。")
            continue
        print(f"  {task['scene']}-{task['index']} 不像（{task['score']:.2f}），自动重出一次。")
        again = submit_cover(path, job, name, urls, retry_of=f"{task['scene']}-{task['index']}")
        new_tasks.append(again)
        if again["status"] == "submitted":
            spent_now += CREDITS_PER_IMAGE
            resubmitted = True
        elif again.get("http") in STOP_HTTP:
            print("  钥匙、余额或网络有问题，不再重出。")
            break
    if resubmitted:
        wait_tasks(path, job)
        score_all()

    write_page(path, job)
    spent_total = sum(t.get("credits") or 0 for t in job["tasks"])
    print("结果：")
    for task in new_tasks:
        if task["status"] == "completed":
            score = "—" if task["score"] is None else f"{task['score']:.2f}"
            print(f"  {task['file']}  相似度 {score}  {task['label']}")
        elif task["status"] in PENDING:
            print(f"  {task['scene']}-{task['index']}  还没出完，稍后运行 cover --resume 接着等")
        else:
            print(f"  {task['scene']}-{task['index']}  没出成：{task.get('error')}")
    print(f"这次花了 {spent_total - spent_before:.1f} 积分，这个任务累计 {spent_total:.1f} 积分（约 {spent_total / 10:.1f} 元）。")
    print("记得自己逐张看：字有没有写错、手和画面边缘、人像不像。")
    print(f"看图页：{path / 'index.html'}")
    return 0 if all(t["status"] == "completed" for t in new_tasks) else 7


# ---------- page：看图页 ----------

def write_page(path, job):
    done = [t for t in job["tasks"] if t["status"] == "completed"]
    failed = [t for t in job["tasks"] if t["status"] not in PENDING and t["status"] != "completed"]
    spent = sum(t.get("credits") or 0 for t in job["tasks"])
    order = {"像": 0, "可能不太像": 1, "没找到脸，没法比": 2, "不像": 3}

    def card(task):
        score = task.get("score")
        label = task.get("label") or ""
        level = {"像": "hi", "可能不太像": "mid", "不像": "lo"}.get(label, "mid")
        name = Path(task["file"]).stem
        asked = SCENE_ZH.get(task["scene"]) or (task.get("custom") or "")
        number = "" if score is None else f" <b>{score:.2f}</b>"
        link = html.escape(urllib.parse.quote(task["file"]))
        return (f'<figure class="card"><a href="{link}" target="_blank"><img src="{link}" loading="lazy" alt=""></a>'
                f'<figcaption><div class="tag">{html.escape(name)}</div><div class="ask">{html.escape(asked)}</div>'
                f'<div class="score {level}">{html.escape(label)}{number}</div></figcaption></figure>')

    heads = sorted((t for t in done if t["scene"] == "头像"), key=lambda t: order.get(t.get("label"), 9))
    covers = sorted((t for t in done if is_cover(t)), key=lambda t: order.get(t.get("label"), 9))
    others = sorted((t for t in done if t["scene"] != "头像" and not is_cover(t)), key=lambda t: order.get(t.get("label"), 9))
    refs = "".join(f'<img src="{html.escape(ref)}" alt="">' for ref in job_refs(job))
    sections = ""
    if heads:
        sections += f'<h2>头像</h2><div class="grid">{"".join(card(t) for t in heads)}</div>'
    if others:
        sections += f'<h2>半身照</h2><div class="grid">{"".join(card(t) for t in others)}</div>'
    if covers:
        sections += f'<h2>封面</h2><div class="grid">{"".join(card(t) for t in covers)}</div>'
        style_imgs = "".join(f'<img src="{html.escape(s)}" alt="">' for info in (job.get("covers") or {}).values() for s in info.get("styles", []))
        if style_imgs:
            sections += f'<h2>封面用的样式参考（脸已在本机打码）</h2><div class="refs">{style_imgs}</div>'
    if failed:
        items = "".join(f"<li>{html.escape(t['scene'])}-{t['index']}：{html.escape(str(t.get('error') or t['status']))}</li>" for t in failed)
        sections += f"<h2>没出成的</h2><ul>{items}</ul>"
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>活人感照片</title>
<style>
:root {{ --bg:#f6f4f0; --ink:#1d1d1b; --sub:#6b6862; --line:#e2ded6; --hi:#1f7a4d; --mid:#9a6b00; --lo:#b3261e; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.7 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:40px 24px 80px; }}
h1 {{ font-size:28px; margin:0 0 6px; }} h2 {{ font-size:21px; margin:42px 0 12px; }}
.meta, .note {{ color:var(--sub); font-size:14.5px; }} .note {{ margin-top:8px; max-width:860px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:16px; }}
.card {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
.card img {{ width:100%; display:block; aspect-ratio:3/4; object-fit:cover; }}
figcaption {{ padding:8px 12px 12px; font-size:13.5px; }} .tag {{ font-weight:600; }} .ask {{ color:var(--sub); }}
.score {{ margin-top:4px; }} .score b {{ font-size:15px; }}
.score.hi {{ color:var(--hi); }} .score.mid {{ color:var(--mid); }} .score.lo {{ color:var(--lo); }}
.refs {{ display:flex; gap:10px; flex-wrap:wrap; }} .refs img {{ height:150px; border-radius:8px; }}
</style></head><body><main>
<h1>活人感照片</h1>
<div class="meta">出好 {len(done)} 张｜花费 {spent:.1f} 积分，约 {spent / 10:.1f} 元｜图片点开是原图，原图在 out 文件夹</div>
<p class="note">每张图下面的数字，是它和参考照片的人脸相似度，由本机的人脸比对程序算出，最高是 1。{SAME_PERSON} 以下基本不是同一个人，{LOOKS_LIKE:.2f} 以上通常看着像。它只能分出大的差别，像不像最后以本人的眼睛为准。</p>
{sections}
<h2>用的参考照片</h2><div class="refs">{refs}</div>
<h2>用之前</h2>
<p class="note">这些图是 AI 生成的。发到小红书等平台时要按平台规则声明含 AI 生成内容，图片里也带着模型加的隐藏标记。不要用在证件、签证这类要求真实拍摄的场合。</p>
</main></body></html>"""
    (path / "index.html").write_text(page, encoding="utf-8")


def cmd_page(args):
    path = job_dir(args.job)
    job = load_job(path)
    write_page(path, job)
    target = path / "index.html"
    print(f"看图页：{target}")
    if args.open:
        try:
            if platform.system() == "Darwin":
                subprocess.run(["open", str(target)], check=False)
            elif platform.system() == "Windows":
                os.startfile(str(target))  # type: ignore[attr-defined]
            else:
                subprocess.run(["xdg-open", str(target)], check=False)
        except Exception:
            pass
    return 0


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(prog="rp", description="活人感照片")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="本机检查照片并裁出参考图")
    p.add_argument("photos", nargs="+", help="照片文件，或放照片的文件夹")
    p.add_argument("--job", help="任务目录（默认在 ~/Pictures/real-portrait/ 下新建）")
    p.add_argument("--same-person", action="store_true", help="用户已确认这些照片都是本人，跳过“是不是同一个人”的检查")
    p.set_defaults(run=cmd_check)
    p = sub.add_parser("identity", help="记下这个人的固定描述（用英文短语）")
    p.add_argument("--job", required=True)
    for key, text in (("who", '谁，例："a young Chinese man"、"a woman in her thirties"'), ("pronoun", "he / she / they"),
                      ("hair", '发型，例："black, short and tidy"'), ("glasses", '眼镜，例："thin metal-frame glasses with clear lenses"；不戴写 none'),
                      ("clothes", "衣服，默认纯黑圆领卫衣"), ("background", "背景，默认浅灰素墙"), ("extra", "必须保留的特征，一句英文"),
                      ("skin", "改写肤质那一句（整句英文）；不填用默认的“看得见毛孔和细纹”"),
                      ("groom", '用户要求的轻度修饰，一句英文，例："He is clean-shaven, with no stubble or beard shadow"；不填就不修饰')):
        p.add_argument("--" + key, help=text)
    p.set_defaults(run=cmd_identity)
    p = sub.add_parser("shoot", help="出图。不带 --confirm 只报价")
    p.add_argument("--job", required=True)
    p.add_argument("--test", action="store_true", help="试拍 2 张头像")
    p.add_argument("--scenes", help="例：头像:2,指上方,大笑。可选：" + "、".join(SCENES))
    p.add_argument("--custom", action="append", help='自定义动作："名字=英文描述"，可写多次')
    p.add_argument("--budget", type=float, help="这次最多花多少积分（默认是报价的 1.5 倍）")
    p.add_argument("--confirm", action="store_true", help="用户已同意报价，真的出图")
    p.add_argument("--resume", action="store_true", help="接着等上次没出完的、接着下载没下完的，不新出图、不自动重出")
    p.set_defaults(run=cmd_shoot)
    p = sub.add_parser("cover", help="照样式参考给新主题做封面。不带 --confirm 只报价")
    p.add_argument("--job", required=True)
    p.add_argument("--styles", nargs="+", help=f"喜欢的封面图，1 到 {MAX_STYLES} 张，只借样式")
    p.add_argument("--look", help="英文：要从样式参考里学什么（标题字、配色、构图、场景、光线、装饰）")
    p.add_argument("--scene", help="英文：这张新封面的画面，人在哪、做什么、和什么道具在一起")
    p.add_argument("--title", help="大标题，原样写上封面")
    p.add_argument("--above", help="标题上面的一行小字，可不填")
    p.add_argument("--below", help="标题下面的一行字，可不填")
    p.add_argument("--clothes", help="英文：这张封面里穿什么；不填用 identity 里的衣服")
    p.add_argument("--name", help="这组封面的名字，用作文件名，默认“封面”")
    p.add_argument("--n", type=int, default=1, help="出几张，1 到 4，默认 1")
    p.add_argument("--budget", type=float, help="这次最多花多少积分（默认是报价的 1.5 倍，且至少多留一张的钱给自动重出）")
    p.add_argument("--confirm", action="store_true", help="用户已同意报价，真的出图")
    p.add_argument("--resume", action="store_true", help="接着等上次没出完的封面、接着下载没下完的，不新出图")
    p.set_defaults(run=cmd_cover)
    p = sub.add_parser("page", help="重新生成看图页")
    p.add_argument("--job", required=True)
    p.add_argument("--open", action="store_true", help="生成后打开")
    p.set_defaults(run=cmd_page)
    args = parser.parse_args()
    sys.exit(args.run(args) or 0)


if __name__ == "__main__":
    main()
