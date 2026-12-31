"""The sample shop: simple drawings, so that no photo of a real shop is needed."""
from PIL import Image, ImageDraw

COLOURS = {"red": "#c8322b", "blue": "#2b5fc8", "green": "#2e8b4f", "yellow": "#e3b71c", "black": "#26282b", "pink": "#e27fae"}
PAPER = "#f3f1ec"


def draw_mug(d: ImageDraw.ImageDraw, c: str):
    d.arc((150, 95, 225, 180), -100, 100, c, 16)
    d.rounded_rectangle((60, 70, 170, 205), 14, c)


def draw_shirt(d, c):
    d.polygon([(90, 55), (30, 95), (55, 130), (80, 115), (80, 215), (176, 215), (176, 115), (201, 130), (226, 95), (166, 55), (128, 75)], c)


def draw_bag(d, c):
    d.arc((85, 30, 171, 130), 180, 360, c, 12)
    d.rounded_rectangle((45, 85, 211, 215), 18, c)


def draw_bottle(d, c):
    d.rectangle((112, 30, 144, 85), c)
    d.rounded_rectangle((85, 80, 171, 225), 22, c)
    d.rectangle((85, 125, 171, 175), PAPER)


def draw_hat(d, c):
    d.ellipse((25, 145, 231, 195), c)
    d.pieslice((70, 60, 186, 260), 180, 360, c)


def draw_chair(d, c):
    d.rectangle((75, 35, 90, 220), c)
    d.rectangle((75, 45, 165, 100), c)
    d.rectangle((75, 135, 185, 152), c)
    d.rectangle((170, 135, 185, 220), c)


def draw_lamp(d, c):
    d.polygon([(95, 40), (161, 40), (200, 120), (56, 120)], c)
    d.rectangle((123, 120, 133, 205), c)
    d.ellipse((85, 198, 171, 222), c)


def draw_sock(d, c):
    d.polygon([(95, 35), (155, 35), (155, 140), (215, 180), (200, 215), (165, 220), (95, 165)], c)


KINDS = {"mug": (draw_mug, 250), "shirt": (draw_shirt, 700), "bag": (draw_bag, 1200), "bottle": (draw_bottle, 400),
         "hat": (draw_hat, 550), "chair": (draw_chair, 2400), "lamp": (draw_lamp, 1600), "sock": (draw_sock, 150)}


def draw(kind: str, colour: str) -> Image.Image:
    image = Image.new("RGB", (256, 256), PAPER)
    KINDS[kind][0](ImageDraw.Draw(image), COLOURS[colour])
    return image


def sample_products() -> list[tuple[str, str, int, Image.Image]]:
    """48 invented products as (name, group, price, picture)."""
    return [(f"{colour} {kind}", kind, price + 10 * number, draw(kind, colour))
            for kind, (_, price) in KINDS.items() for number, colour in enumerate(COLOURS)]
