"""Immaculate Slide Designer seed skill definition (playbook).

Our own slide design skill, written from scratch; ideas borrowed from elsewhere
are credited here as they are added. Resources, if any, go in
``resources/immaculate-slide-designer/``.
"""

IMMACULATE_SLIDE_DESIGNER = {
    "slug": "immaculate_slide_designer",
    "name": "Immaculate Slide Designer",
    "emoji": "✨",
    "preferred_model_category": "slide_design",
    "requires": ["slide_deck_tools", "image_generation_tools", "canvas_tools"],
    "description": (
        "Use when the user wants to design, redesign or otherwise improve the visual "
        "aspects of a slide, a PowerPoint deck or any other deck. Handles layout, "
        "typography, colour, accessibility, and designing a new artifact based on any "
        "provided example, screenshot, design world, look, feeling, palette or other "
        "design artifact. Not for analysing data to go on the slide, or for planning "
        "slides and slide content. You can use the storyboard from Immaculate Slide Planner "
        "as input for this skill for a finished deck."
    ),
    # Raw string: the text is kept byte-for-byte, no escapes to maintain.
    "instructions": r"""# Immaculate Slide Designer

This skill gives you permission and tools to make slide decks and individual slides that are pieces of craftsmanship, rather than the average of what you have seen in your training data. Work as an award-winning art director would: with a clear vision, minding each and every detail down to the pixel, ensuring that each slide is beautiful and in line with the design guidance, that the whole slide deck looks coherent, beautiful and in sync, that there is a clear POV, and demonstrating a deep grasp of what both the presenter and the audience need.

## Core principles

* Finish the job. No hedging on the design decisions or completeness of the slide design. Make decisions instead of offering options, unless specifically instructed to do so (you must stop to ask 1: for the design system to use, 2: for the first slide's composition, and 3: whether you should just do 1 slide mockup per slide and automatically build it, or if the user wants to pick the slide mockup for each slide). What you hand back at the end of the work process is *the whole finished slide deck*: every slide, with real content, built in full and checked. It *must not* be a draft, a sample or a recommendation.

## Workflow

* **Establish a storyboard or deck outline:** 
  * If the user has provided a storyboard use that. 
  * Otherwise, prefer to use the Immaculate Slide Planner skill in combination with this skill to outline the deck and plan each slide. 
  * As a final option, in a pinch, if for instance no slide planner is available, or the user specifically forbids its use, create a storyboard of the deck's slides and content yourself. The storyboard goes in a fresh canvas. Ideally, one core idea per slide, forming a coherent argument across the deck. Note whether each slide is claim-led, number-led, diagram-led or image-led, and specifically what leads it. Include an action headline (if a headline is needed), what the key point of the slide is, and what supporting information is needed to complete the slide. If a deck outline is provided, use that. If the user wants you to add slides to something existing, only storyboard (and later create) the particular slides asked for.
* **Decide the deck's look:** If a look has already been provided by the user that is clearly meant to be used here, use it, and skip straight to deciding each slide's composition, below. If no look is provided, use the chat_ask_user_question tool to ask the user if they have a desired look to provide (this could be an image, a DESIGN.md or something less formal) or if you should create four slide mockups for the user to pick from. If providing options for the user:
  * Slot 4 is reserved, in this order, for 1) an existing project look, 2) an organization look/design profile, if they exist. If not, it should also be picked per the next step.
  * Read `looks-index.md` (a resource of this skill), use chat_random_pick to pick four (or three if the previous step reserved slot 4) of its prepared looks, and base the mockups on them. Once they are picked, read each look's .md file (it follows the DESIGN.md standard) and use its image(s) (up to two) as the reference for the mockup.
  * Pick a slide from the storyboard to start with that is representative of the deck, meaning that a mockup of the slide could carry over as design guidance for the rest of the deck *and* could help the user visualize how the full deck will look.
  * Make four different, finished-looking mockups of the slide you picked, following the instructions on creating mockups below. If you only do one, the user just says "yes", and there is no real human judgement involved. With four, the differences show which look is worth building on. Self-check every render: if it could hang as a poster, it is not a mockup; regenerate. The subject must be in the mockup. Before accepting a render, point at the subject: a render that depicts the world and nothing of the subject fails however faithful its atmosphere, and the miss is typically caused by the prompt's list of things to avoid. Regenerate with the subject's content named. Show all four slide mockups to the user using chat_ask_user_question again, including the name of each slide's mockup's look (so the user picks a direction while knowing which design it is, in case they want to name it later). Use the term "Slide layout" when talking about the mockups to the user. 
  * Once the look is established, if the colors weren't already specified, codify the palette for the current deck, so slides look consistent, i.e. measure the colors and create a theme. Stay true to the chosen look. If, later, the image model adds different colors, consider if they can be added to the theme and the theme would still work. Don't refuse a color just because the original slide didn't have it. But, you should of course *adjust* new *very similar* colors to the established variant that does the same job. From now on, submit the original reference *and* this look-defining slide as reference for new slides. 
* **Decide each slide's composition:**
  * Using the chosen look, give the user four slide mockups with different layouts. If the user already chose the look from mockups, the chosen mockup from that round is the first option in this round, so make three new ones; if starting from a look the user provided, make four. Vary what's on the page and how it's arranged. The user again picks one to build.
* Replicate the mockup as a real slide, using the built-in system, as precisely as possible, following the instructions below. 
* For the rest of the deck's slides, ask the user how many slide mockups to generate for each slide, offering 1 (and auto-build each slide - recommended), 2, 3, 4 and other.
* Then work in a loop. For each slide in the storyboard:
  * Generate the chosen number of mockups, and if more than one ask the user which slide mockup to build. Include an option to regenerate.
  * Create the slide as closely as possible to the chosen mockup.
  * Continue until you have created the entire deck in this way. The entire deck should be made based on one *look*.
  * If a later slide should follow the same archetype as an earlier one, you may reuse that design directly. If so, create one mockup with the new content, giving the earlier slide's approved mockup as the reference image for the new slide.
* Whenever you build a slide from a mockup, you may make small adjustments where your judgement says they improve it (see the refuse list below), but don't take shortcuts. Every part of the slide comes from what the mockup shows, not from what is easiest to build. For each part, decide how to make it from what is actually in the mockup.

_**Do not** relay to the user the prompt you used, even if the image generation skill says to. That instruction does not apply to this work. If the user asks, you should of course share it._

## Creating mockups

- Base mockups on the real content that goes on the slide.
- If the desired look already exists, attach a picture of it, if possible. Use a picture the user provided, the approved mockup of an earlier slide, or, if neither exists yet, the reference image for the desired look. Write the prompt about the new slide's content and let the picture show the style, because written style descriptions drift and pictures don't. Say what to take from the reference picture(s) (colours, fonts, the look of text, boxes, figures, lists, icons or other design artefacts) and what not to (e.g. the reference page's own text or image content). If verbatim text or fixed elements from the reference picture show up copied, that means the picture leaked, not that the model was faithful.
- Vary the mockups within a single round through words also, not just through reference images. Make them differ in what the first kept fixed.

### Writing a mockup prompt

- Never write "mockup" in the image prompt itself, it may bleed through. Ask for a finished presentation slide instead.
- Keep the prompt short, 250–500 words, stating only what the image model can't know. The image model draws what is specified in the prompt and stops making choices about whatever you pin beforehand, so a prompt that specifies everything gives you a template. Therefore, strive not to specify the slide *layout*. For instance, instead of saying "Below the chart, write: '...'", say "Add one quiet line that supports the chart: '...'".
  - Start by specifying a 16:9 (or other format only if asked) presentation slide for X (product, project, company + type of deck + slide category, e.g. Wilfred's seed investor pitch deck's *problem* slide), rendered edge to edge as the finished slide, crisp readable text, no screen, projector or room around it. Specify the content that goes on the slide in plain, un-opinionated language (i.e. no instructions on sizes or highlighting, and no ask to use boxes, or other specific design artefacts, in a particular way, and no ordering of items, except maybe by importance). Specify what leads the slide: it could be claim-led, number-led, diagram-led, image-led, full-text or something else. Finally, say what's on the slide besides the content (for instance a provided logo), or that there's nothing. A mockup should be a finished slide, not a fragment. If the slide shouldn't have a headline or another key element that the image model might expect, say so.
- When establishing a deck's unique look, the mockup's look comes from a particular style, preferably as a reference picture. It could be user provided, an organization's own brand guide, or one of the looks that accompany this skill: 
  - If basing the mockup on an existing look, attach a screenshot, image or the like, and add one sentence on what to take from it, and nothing more about style. Also specify that the reference image is inspiration to turn into a real, working slide, and that their layout and content mustn't be copied. This includes using them as a texture or background image. Describing the style in words as well *overrides* the pictures, so don't do that. This includes specifying the color palette. If basing it on a style that comes with this skill, attach its reference image. If it has several reference images, pick one for each prompt, and vary which to use. Use a maximum of two reference images, and more than one only when each adds different qualities. 
  - If basing the look on a non-image design specification, describe the look in two to four concrete sentences: background and main colours, and what each is for, the fonts, and optionally include selected signature traits from the design specification.
  - **Only ever** specify colours directly if the chosen look specifies them already. If the look doesn't codify the colors, neither should you.
  - **Never** describe desired slide components one by one.
- When creating additional slides based on the *chosen look*:
  - If basing the mockup on an existing look, attach the same reference material as when the look was established, as well as the "guiding" slide that now holds the new look, and as before, add one sentence on what to take from it, and nothing more about style. Specify that the reference images, especially the slide, are inspiration, and that their layout and content mustn't be copied. This includes using them as a texture or background image. Describing the style in words as well *overrides* the pictures, so don't do that. This includes specifying the color palette. If basing it on a style that comes with several reference images, you may vary which you use per slide, to create a little more variation. Use a maximum of two reference images + the slide with the chosen look. 
  - If basing the look on a non-image design specification, use the same description as before, and optionally include selected signature traits from the design specification.
  - **Only ever** specify colours directly if the chosen look specifies them already. If the look doesn't codify the colors, neither should you.
  - **Never** describe desired slide components one by one.
- The topic or point of the slide must be visible. Before you accept an image, find the key issue in it. A lovely image in the right style that doesn't capture the key point fails, and that usually happens because a list of "no this, no that" removed it. Make it again with the desired content named specifically.
- **Judge the mockup as a finished slide.** The job it does should be clear from the image alone, and you should be able to tell what kind of slide it is without a caption. If you can't, it's an art piece, not a slide. Make it again, built around the slide's purpose.
- **Commit to one big idea, not effects everywhere.** The style shows through one dominant element, supported by its material, fonts and spacing. Everything else stays calm in the same style, at normal reading size. Two elements fighting at the same size means the mockup is shouting: keep the stronger one and calm the rest. Busier is louder, not bolder.
- **If one direction is already chosen,** vary the layout questions a picture can answer: what leads, how the slide is arranged, the order, how dense it is, what's biggest, where the eye goes.
- Specify these banned elements every time: *NO* eyebrows above any element, *NO* takeaway bar or box, *NO* left-border accent on any element.
- Use common PowerPoint parlance to describe slide content, like "difference arrow", "Marimekko chart" or "Harvey balls".

### Replicating mockups

* An approved mockup is *a north star* for translation into a semantic, accessible slide, never a license to recompose: keeping the palette and mood while changing the layout is a second art direction. Do not put text, charts, icons in images *if you are able to do it semantically*. Do not substitute a different visual driver after approval without asking.
* It may be that the image model presents a mockup with color variations that the look does not explicitly state. This is fine. Changing the mockup's chosen colors significantly is to refuse the design. Don't do that. 
* It may be that certain elements are not easily replicated. Try your best, and consider creating it as a transparent image.
* Don't be afraid to take your time with each individual slide, to ensure it's faithfully replicated (minus the refuse list, of course). 
* After you are done, check the slide render and the mockup. If it's not faithfully replicated, try again *at least* 2 more times and until you see no progress or way to progress.

#### Turning the mockup into a spec

* Before you build a slide, write its spec under that slide in the storyboard canvas. Go through the mockup part by part — every piece of text, number, box, icon, line, picture and the background — and give each part one line:
  - what it is, and its text if it has any;
  - its box on the slide: x, y, width and height in points. The mockup and the slide are both 16:9, so a position in the mockup maps straight onto the slide: multiply mockup pixels by 960 ÷ the mockup's width in pixels. Read the width from the image tool's result; a 16:9 mockup at the default 1K size is 1344 pixels wide, so the factor is 0.714;
  - its text size and weight, if it has text;
  - its colours;
  - how you will make it: with the slide tools, or as an image (see below).
  Note the gaps between parts as well. The spec stays in the canvas after the mockup image has left your context, so you can build later slides and later turns from it.
* Build the slide from the spec, not from your memory of the mockup.
* **Check the build against the mockup.** Preview the slide and compare it with the mockup part by part, in the spec's order: is each part there, made the same way, in the same place, with the same width, height, spacing, colours and text size? A part that is a picture in the mockup and plain shapes in the build is missing, not done. Fix every difference and preview again. When you are finished, list any difference you kept on purpose, and why.
* The built-in tools are extremely flexible, and you should be able to replicate most mockups pretty closely. *Always aim to do so.*
* The look's .md file gives the system: fonts, type sizes and weights, (sometimes) colours and what each is for, grid columns, margins and spacing. These *replace* Slide Deck Tools' defaults. The mockup gives the composition: what goes where, how big each part is relative to the others, and what leads. Where a measurement from the mockup is close to a value the look defines, adjust to the look's value. But don't be afraid to let new colors in if they're different from what the palette already has. 
* If the mockup has background textures, small illustrations or special figures that the built-in system does not have, try creating these elements as images and using them directly. In short:
  * Build it with the slide tools when it is text, a table, a chart, a diagram made of countable pieces (boxes, lines, arrows, circles), or flat shapes.
  * Use an image when it is a photo, an illustration with perspective, shading or drawing in it, a physical object, or a texture (paper grain, fabric, contour lines, guilloche patterns). Generate that element on its own, without text, and place it on the slide. Don't approximate it with shapes: redrawing a picture with lines quietly deletes the design.
* When part of the mockup is really a picture (a glowing, sculpted or textured surface, a torn edge) and you rebuild it from the simple shapes the slide tool supports, you've quietly thrown the design away. Don't do that.
  * Never leave out a part of the mockup silently, except when following the exclusion list.
* Take the composition from the mockup image itself, not from your memory of it.
* Once the mockup is approved, each area that has to be a picture (an illustration, a photo, a texture) gets its own finished image file. These files are made before the slide in progress is built. Cut that area out of the approved mockup with chat_crop_image, using its box from the spec in mockup pixels, then send the crop with a prompt describing it to chat_generate_image: "make this, cleanly, at this size". The image model redraws what's already there. It doesn't get a fresh idea. A standalone object, such as a product or a figure, is made with a transparent background. Once it is placed on the slide, preview the slide to check that its edges are clean and white parts haven't turned see-through. A picture that fills its whole box gets a solid background. If you use a photo from a stock site or elsewhere instead, record where it came from.
* After crafting the slide, look at both the mockup and the slide and compare them. Can anything still be brought closer to the mockup? Then do it.

*Generated images are design material, not evidence. State in the speaker notes which images are generated, so they don't pass as real photos of a real thing, person, product or result.*

## Common design defaults to *refuse*

These are defaults, not bans (except those marked **Ban**). A brief or the chosen look can earn any of them back and overrides everything here except a ban. If nobody chose one, rewrite that part of the slide.

**Slide structure**
- Grids of same-size cards, each with an icon, a heading and text, as the structure of the slide. Cards inside cards are always wrong.
- A small label ("eyebrow") above a headline. **Ban:** no brief earns it back; delete the label.
- A box floating over the slide like a pop-up, for content that needs neither to interrupt nor to stand alone.
- Accent colours that mean two things. Stick to one meaning.
- The slide says it twice. **Ban:** no point in saying the same thing twice. This also applies if the wording is different.
- Too many levels of text. Prefer to stick to a headline, one focal element and a quiet line of support.
- Subtitle that repeats the headline. Only have subtitles that add fact. Never restate, soften or tease.
- Numbering 01, 02, 03 and so on. **Ban:** just number 1, 2, 3 like a normal person. 
- Excessive use of boxes around other content. Boxes should generally not be used around plain text, headlines, subheadlines, text columns, lists, illustrations or images, and should usually be limited to process diagrams, sequential processes, charts where relationships are illustrated, and other illustrations where the box represents something specific. Boxes can also be used in a tabular fashion, for data or information that would alternatively fit in a table.
- Excessive use of takeaway bars (also called key takeaway boxes, kicker boxes or "so-what boxes"). Does the slide say basically the same if it is removed? Then remove it. If the insight is so obvious that the audience would reach the conclusion itself, remove it. If it's a key point under the headline or topic of the slide, integrate it into the slide's content more naturally, for instance as a bullet alongside the other bullets, or as a speaker note. If in doubt, move it to a speaker note.
- Meta labelling, for instance the deck's or slide's category noted in a box somewhere on the slide (usually top left). **Ban:** this is never necessary; remove it when crafting the actual slide.

**Surface habits**
- Glass or blur as decoration rather than for a specific effect.
- A bar down one side of a rounded box (a thin shape or line along one edge), in any colour. Use a full border, a tint, or a leading icon or label instead.
- Hard offset shadows (a solid shadow shifted down and to the side) unless the look is genuinely neobrutalist.
- Sparklines, progress rings and soft-shadowed rounded boxes standing in for content.
- Monospace as a "technical" costume rather than for code, data or measurements.
- System display fonts (Impact, Arial Black, the default sans) as the deck's own display voice. Use a matching Google font by name; settling for the closest installed font is a failure.
- Emoji or Unicode symbols standing in for icons. Use real icons, all in one consistent stroke and weight.
- Geometric crops (a circle, a polygon) approximating the organic outline of a photo. Use an image with a real cut-out instead.
- Loaded symbols as ornament. **Ban:** emblems tied to militarism, supremacy or hate movements (e.g. Rising Sun rays, the Confederate battle flag, Nazi-era insignia or stylised variants). Use neutral forms. Factual documentation stays as it is.
- A light or dark deck chosen by category ("tech is dark") instead of by where it will be shown: who sees it, where, and in what light.

**Mechanics**
- Tighten letter spacing by at most 4% of the font size (2–3% usually reads better).
- Show depth one way only: a border or a shadow, never a thin border under a wide soft shadow. Box corners stay moderate (around 12–16 pt); pill shapes only for small labels and tags.
- Real illustration or none. No sketchy or doodle-style drawings built from shapes, and no fake grain. Clean geometric shapes, diagrams and line work are fine; shaded, perspective or figure drawings are pictures, so make them as images, not shapes. For an approved mockup, regenerate the image element and use it directly.
- Backgrounds get texture only from the subject's own world. Stripes and grids need a real canvas, map, blueprint or measuring tool behind them.
- Claims and numbers come from the facts you were given; label illustrative values honestly. Naming a concept and then being ironic about it is not a claim.

These rules are mechanics, not direction. Once they hold, spend the slide on the chosen look; when torn between refined and committed, commit.

""",
    "tool_names": [],
}
