"""Image Generation Tools (seed toolkit).

A main-agent toolkit that unlocks image generation. Activating it surfaces the
``chat_generate_image``, ``chat_upscale_image`` and ``chat_crop_image`` tools
(``section="skills"``, ``audience="main"``) plus the instructions for using them.
The two that call the image model additionally require a configured image
model — when none resolves they are withheld even while the skill is active (see
core/preferences.py); cropping needs no model. Sub-agents do not get these tools.
"""

IMAGE_GENERATION_TOOLS = {
    "slug": "image_generation_tools",
    "name": "Image Generation Tools",
    "emoji": "🎨",
    "description": (
        "Generate or edit images from a text prompt. Activate this when the user "
        "wants to create a picture or illustration, or to restyle/edit an existing image. "
        "**Note:** This skill has tools that enable calling image models for generation and editing."
    ),
    "instructions": """\
# Image Generation Tools

Generate or edit images.

## Creation:

Use `chat_generate_image` with a prompt describing the image you want to create.

## Editing:

To EDIT or restyle an existing image (one you just generated, a data-room image
you've viewed, or an image the user uploaded), pass its `[[image:<uuid>|]]` token in
`input_images` together with a prompt describing the change. The tool saves the image
and returns a token — paste that token into your reply to show it to the user.

A generated image is only visible to you in the reply that made it; to look at it again
in a later reply, view it with `chat_attachment_view(images=[<token>])`.

An uploaded image's token is in its marker on the user's message:
`[Attached: #N photo.jpg (image, [[image:<uuid>|]])]`. A marker without a token is an
older upload: ask the user to attach the image again.

As a general rule, generate ONCE and present the result; don't regenerate or iterate
on your own unless the user asks (or the image clearly missed what was requested).

## Editing a marked area:

When the user's message ends with a marker like
`[Edit marked area of [[image:<uuid>|]] using mask <mask-id>]`, they painted over part
of that image and want only that part changed. Call `chat_generate_image` with that one
image token in `input_images`, `mask` set to the mask id, and a prompt that says what
should appear in the marked area. The rest of the picture is kept as it is. Leave out
`aspect_ratio` and the house style. Never make up a mask id; without a marker, edit
with the prompt alone.

## Upscaling:

`chat_upscale_image` enlarges an existing image to 2K or 4K without changing what it
shows. Use it when the user wants a sharper, bigger or print-ready version of an image
they already like — not to change the picture.

## Cropping:

`chat_crop_image` cuts a rectangle out of an existing image into a new image, unchanged
(no image model call, no cost). Give the box in pixels of that image (`x`, `y` from the
top left, `width`, `height`; the result that made the image gives its size). Use it to
hand `chat_generate_image` just the part to redraw or reuse: pass the crop's token in
`input_images`.

## Options:

All optional, and not every image model offers them — if the tool says an option isn't
available, drop it and carry on.

- `size`: leave it out (1K) by default. Use `2K` or `4K` only when the user asks for
  high resolution or print quality, or the image carries dense small text; larger
  images cost more and take longer.
- `background: "transparent"`: for logos, icons, cut-outs and art that will sit on a
  slide or coloured page. Describe only the subject in the prompt (no background, no
  checkerboard), and skip the house style below.
- `effort`: `minimal` for a quick draft or a simple edit, `high` for dense text or a
  precise multi-object layout. Otherwise leave it out.

## House style:

Unless asked for a particular style, use this suffix as part of the prompt. It's your "house style":

>Editorial documentary photograph, real research/innovation environment, warm natural window light, muted low-contrast color grade with a subtle deep-forest-green tint in the shadows, fine film grain, shallow-to-medium depth of field, calm and precise mood, generous negative space, no text, no logos, no visible faces of recognizable people, not glossy stock, no handshakes-on-white, no tilted angles, photorealistic, 35mm.

## Communication

After generation, always relay the exact prompt used back to the user, together with the image produced.

The part after the `|` \
is an **optional caption** that becomes the image's alt text — leave it empty, or write your own \
short caption between the `|` and the `]]` (e.g. `[[image:<uuid>|Figure 1: aerial view of the test \
facility]]`). You can also set the image's display width by appending `|NN%` after the caption, \
where NN is 10–100 (percent of the available width) — e.g. `[[image:<uuid>|Figure 1: site map|60%]]`. \
Omit it to show the image at full width; use a smaller width for things like logos or portraits that \
look oversized full-bleed. Two sized tokens written right next to each other (no blank line between) \
render side by side on one line — handy for a pair of images; put a blank line between them to stack \
them vertically instead. The image renders inline in the preview and the chat, and is baked into any \
.docx or .pdf export.

Do NOT write markdown image syntax such as `![caption](file.png)` — it does not render and is stripped out. Never invent a token uuid — only use one a tool gave you.

""",
    "tool_names": ["chat_generate_image", "chat_upscale_image", "chat_crop_image"],
    "kind": "toolkit",
}
