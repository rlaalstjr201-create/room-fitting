"""What the shop's photos and words say of a pair of trousers, as one small form: the kind of waist, the pockets, the cloth. Asked of a fresh Claude that
sees the page's pictures and nothing else (claude_read.ask), so that no value is written by hand for one product.

    read(folder, title, photos)  -> the form, kept in <folder>/read.json; asked again only for another title, other photos,
                                    or where the answers did not agree

Every question is asked twice, side by side, and what the two do not agree on a third time: it stands if two of the three say so, else it is null.
What cannot be the same word for word (the cloth's description) is taken from the first answer that has any."""
import collections
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

import claude_read

WIDE, TALL = 1000, 1400      # px: a longer picture is cut, or its small print cannot be read
CHOICES = {
    "kind": ("trousers", "shorts", "skirt", "overalls", "other"),
    "waist": ("fixed", "part elastic", "elastic"),
    "drawstring": (True, False),
    "fly": (True, False),
    "pattern": ("plain", "check", "stripe", "print", "washed denim"),
    "stretch": ("none", "slight", "high"),
    "brushed_inside": (True, False),
    "front_pockets": ("slant", "curved", "side seam", "none"),
    "back_pockets": ("welt", "patch", "flap", "none"),
    "back_pocket_count": (0, 1, 2),
    "leg_pockets": ("none", "cargo", "tool"),
    "crease": (True, False),
    "pleats": (0, 1, 2),
    "topstitch": ("none", "same colour", "contrast"),
    "hem": ("plain", "cuffed", "elastic", "drawcord"),
}
PHOTOS = ("worn_front", "worn_back", "flat_front", "flat_back", "swatch")
WORDS = ("cloth", "fibres", "weight", "lining")
PROMPT = """These pictures are all the photos of one shop page (long ones are cut into pieces; the file names are in the page's order). The product is: %s
Other garments, the brand's history and other colours may be among them: describe only the product, in the colour named.
Answer with one flat JSON object and nothing else. Give null for what no picture shows or says; never guess.
"kind": "trousers", "shorts", "skirt", "overalls" (with a bib or straps) or "other"
"waist": "fixed" (cut to size, closed by a zip or buttons, no gathers seen), "part elastic" (such a waist, gathered only at the sides or back, or
 elastic hidden inside) or "elastic" (gathered all round)
"drawstring": true or false, a cord at the waist. "fly": true or false
"pattern": "plain", "check", "stripe", "print" or "washed denim"
"stretch": "none", "slight" or "high", as the page says. "brushed_inside": true or false
"front_pockets": "slant", "curved" (as on jeans), "side seam" or "none". "back_pockets": "welt", "patch", "flap" or "none". "back_pocket_count": 0, 1 or 2
"leg_pockets": "none", "cargo" (stands out, with a flap) or "tool" (sewn on flat, or a hammer loop)
"crease": true or false, pressed down the front. "pleats": 0, 1 or 2 on each side of the front
"topstitch": "none", "same colour" or "contrast". "hem": "plain", "cuffed", "elastic" or "drawcord"
"cloth": the outer cloth in a few English words, such as "polyester rayon twill suiting" or "cotton duck canvas"
"fibres": the outer cloth's fibres as written, such as "polyester 68, rayon 29, polyurethane 3". "weight": as written. "lining": in a few words
"worn_front": the file that best shows the whole of the product, waist to hem, from the front on a person before a plain ground.
"worn_back": the same from behind
"flat_front": the file that shows the whole product laid flat or alone, nobody wearing it, from the front. "flat_back": the same from behind
"swatch": the file that shows the outer cloth itself from nearest"""


def cut(photos, folder):
    """the photos as small enough pictures in the folder: {a picture's name: the photo it is of}"""
    names = {}
    for i, photo in enumerate(photos):
        with Image.open(photo) as im:
            im = im.convert("RGBA")      # a cut-out lies on white: under its clear parts is any colour, mostly black
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
        if im.width > WIDE:
            im = im.resize((WIDE, max(1, round(im.height * WIDE / im.width))))
        pieces = max(1, -(-im.height // TALL))
        for j in range(pieces):
            name = f"{i:02d}_{j:03d}.jpg"
            im.crop((0, im.height * j // pieces, im.width, im.height * (j + 1) // pieces)).save(Path(folder) / name, quality=88)
            names[name] = Path(photo).name
    return names


def valid(key, value, names):
    """an answer as the form takes it, None if it is none of what was asked for"""
    if key in PHOTOS:
        return value if isinstance(value, str) and value in names else None
    if key in WORDS:
        return value.strip() or None if isinstance(value, str) else None
    said = [c for c in CHOICES[key] if type(c) is type(value) and c == value]      # true is no 1
    return said[0] if said else None


def settled(answers, names):
    """(the form of these answers, the keys two of them do not agree on)"""
    form, open_ = {}, []
    for key in (*CHOICES, *PHOTOS, *WORDS):
        said = [valid(key, a.get(key), names) for a in answers]
        if key in WORDS:
            form[key] = next((v for v in said if v), None)
            continue
        value, times = collections.Counter(said).most_common(1)[0]
        form[key] = value if times >= 2 else None
        if times < 2:
            open_.append(key)
    return form, open_


def read(folder, title, photos, asked=claude_read.ask):
    """the form, with "photos": which file each picture's name stands for"""
    kept = Path(folder) / "read.json"
    of = hashlib.sha256(PROMPT.encode() + title.encode() + b"".join(Path(p).read_bytes() for p in photos)).hexdigest()
    if kept.exists():
        old = json.loads(kept.read_text(encoding="utf-8"))
        if old.get("of") == of and not old["not_agreed"]:
            return old
    with tempfile.TemporaryDirectory(prefix="trousers_") as tmp:
        names = cut(photos, tmp)
        pictures = [Path(tmp) / n for n in names]
        with ThreadPoolExecutor(2) as pool:
            answers = list(pool.map(lambda _: asked(pictures, PROMPT % title), range(2)))
        form, open_ = settled(answers, names)
        if open_:
            form, open_ = settled([*answers, asked(pictures, PROMPT % title)], names)
    form |= {"not_agreed": open_, "of": of, "photos": names}
    kept.write_text(json.dumps(form, ensure_ascii=False, indent=1), encoding="utf-8")
    return form
