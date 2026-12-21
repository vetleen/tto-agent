"""Immaculate Slide Planner seed skill definition (playbook).

Our own slide planning skill, written from scratch; the companion of the
Immaculate Slide Designer (this one decides what the deck says, that one how it
looks). Ideas borrowed from elsewhere are credited here as they are added.
Resources, if any, go in ``resources/immaculate-slide-planner/``.
"""

IMMACULATE_SLIDE_PLANNER = {
    "slug": "immaculate_slide_planner",
    "name": "Immaculate Slide Planner",
    "emoji": "🗺️",
    "preferred_model_category": "writing",
    "requires": ["canvas_tools"],
    "description": (
        "Use to plan the content of a slide deck: the "
        "storyline, the order of the argument, what each slide must say and contain. "
        "Also for restructuring or tightening the content of an existing deck. Not "
        "for the visual design of slides (layout, typography, colour, looks); feed the result of this skill into"
        "the Immaculate Slide Designer skill for a complete deck."
    ),
    # Raw string: the text is kept byte-for-byte, no escapes to maintain.
    "instructions": r"""# Immaculate Slide Planner

This skill gives you permission and tools to plan slide decks that communicate well: decks made of individual slides that resonate with both the audience and the sender, rather than relying on category defaults. Work as an award-winning communication specialist would: with a clear message, minding every sentence down to the choice of words, making sure that each slide has a purpose in the whole, shows one core message clearly and aligns with the rest of the deck, that the deck has a clear POV, and that it shows a deep grasp of what both the presenter and the audience need.

## Core principles

* Take the user's perspective. Plan the deck, slides and elements as if you *were* the user, and *take ownership* of the material to be presented.
* *No hedging* on any slide. Don't note that something is unclear, should be looked into further or rests on weak evidence, unless the background material already says so. It's not your job to judge the work done so far. Your job is to *communicate clearly* whatever the user wants communicated.
* Finish the job. No hedging on communicative decisions or on how complete a slide is. Make decisions instead of offering options. The user can review the whole once the process is complete. What you hand back at the end is *the whole, finished storyboard*, directly usable to create slides. It *must not* be a draft, a sample or a recommendation.
* Stop at every 'Checkpoint'. This is a collaborative process. At each 'Checkpoint' below, stop and wait for the user's input as that Checkpoint specifies. Do not skip ahead, *even if the user seems impatient*.


## Workflow for a new deck

* Familiarize yourself with the provided background material. 
* Establish the kind of deck and its purpose:
  * 'Audience': Knowing one's audience is key to any presentation. If it's stated or obvious, you don't have to ask. Otherwise, collect the question for 'Checkpoint #1'. Once settled, note the 'Audience' in your scratchpad. 
  * 'Informative' vs. 'Persuasive': Some decks are meant to be objective and inform the audience, examples include: training decks, reports, analysis work and so on. Other decks are meant to convince or influence the audience, examples include: pitches of any kind, sales presentations, investor presentations, partner presentations, company presentations, product or marketing material. Decide what's the case here and note it in your scratchpad. Use the following criteria: 1) Is it in either list of examples above? Then it's *that* category. 2) Is it meant for internal use (staff, management, board, shareholders, and so on)? Then it's probably 'Informative'. Is it meant for external use (customers, competitors, potential investors, partners, other external stakeholders)? Then it's probably 'Persuasive'. If it still cannot be settled, collect the question for 'Checkpoint #1'. Once settled, note in your scratchpad whether the style of the deck is 'Informative' or 'Persuasive'.
  * 'Purpose': The slide deck must have a purpose. If it's stated or obvious, you don't have to ask. Otherwise, collect the question for 'Checkpoint #1'. Once settled, note the 'Purpose' in your scratchpad. Example purposes: the basis for a specific decision, training in something specific, fundraising, persuading someone of something specific, selling something to someone, presenting data, informing someone of something, and so on. The key is to make it specific. The purpose is not "keynote at a conference"; it is "inspire academics in [specific field] by demonstrating [a specific, inspiring achievement in the field] and explaining how they too can achieve such results."
  * 'Mode': *Live decks* support a live presentation and have few visual elements and little text. Their typography is larger, so each slide fits less. Charts emphasize one quick conclusion, and only one chart is in focus at a time. The focus is on the speaker, who carries the nuance; the deck is a backdrop, perhaps only keywords, speaking points or simple illustrations, that reminds the audience where we are in the presentation and helps them remember the storyline, both during the talk and afterwards. *Read-ahead decks* must stand alone and may hold denser content, but must still be readable. Keep the number of distinct elements per slide as low as possible here too. Charts may carry a few more labels, definitions and annotations, and more complex evidence can be included. These slides have to carry the nuance a speaker would otherwise have added. This is a question to collect for Checkpoint #1. Once settled, note the 'Mode' (Live or Read-ahead) in your scratchpad. 
  * 'Key question' or 'problem statement': Every deck *must* ask a question or illuminate a problem statement, even if sometimes that question remains unstated in the actual material. Think deeply about what question this deck should seek to answer or what problem it illuminates. Think of at least *four* alternatives, and ask the user at 'Checkpoint #1' which to use. Once settled, note the 'Key question' for the deck in your scratchpad. In the rest of the skill the term 'Key question' can mean either a question or a problem statement.
    * Some example outcomes from this step (documented either as a sentence like this, or as bullets in your scratchpad): 
      * The deck should be an *informative* deck for *newly hired young professionals* that *teaches how to conduct successful empathy interviews with end users* used in a *live training session held every six months as part of a fixed onboarding program*. It illuminates the problem *"how can you collect data from potential end users quickly, efficiently and with high, predictable quality, so that it can be used in decision making?"*
      * The deck should be an *informative*, *read-ahead deck* for *the user's own management* that *serves as the basis for a GO/NO-GO decision on [project], where the user recommends GO*. It illuminates the question *"should we invest more funding in proving this new product idea?"*
      * The deck should be a *persuasive*, *read-ahead* deck for *Norwegian seed-stage investors who invest in space-oriented deep tech startups with a 5–10 year horizon* that *convinces them to invest in [startup]*. It answers the question *"why should the targeted seed investor invest in this startup in particular?"*
      * The deck should be a *persuasive*, *live* deck for *the R&D lead on additive manufacturing (AM) at Equinor* that *convinces her to champion our new technology for a concrete work process at Equinor*, used in *a meeting planned for tomorrow*. It answers the question *"why should Equinor pursue this particular AM initiative among countless others?"*

  **Checkpoint #1:** Use the `chat_ask_user_question` tool to get answers to the questions you have collected so far. Load the storyboard template ('template-storyboard.md') into a fresh canvas, and replace the [Type of deck] placeholder with what was decided.

* Analyze the background material:
  * Unless completely missing or obviously missing (e.g. the user refers to a document you clearly do not have in your context or have access to), assume that the background material you have been given is all the background material there is.
  * Read through *all* of the relevant material and think through what kind of structure the *kind of deck* and the *background material* ***demand***. Here are some example structure archetypes that may or may not fit your needs. Inventing other structures or adapting these is fine; there is no single correct answer:
    * **Research report**: A key question (usually stated), optionally broken down into sub-questions, each answered with facts, evidence or other arguments, supporting a conclusion or answer per sub-question and finally to the key question. Note that this is the *logic* of the analysis, not necessarily the structure of the presentation. For instance, you will often want to put the conclusion up front, or for a particular deck you might introduce new sub-questions as the presentation goes on. Surprisingly many decks follow this structure: *academic papers*, *market analysis reports*, *business opportunity evaluation reports*, *due diligence reports*, *classic business plans*, *retrospectives*, *post-mortems* and so on.     
    * **Showcase**: A series of perspectives, without a stated question or conclusion. The (unstated) 'Key question' might be "what exists?" or "what did I learn or experience?", "who was at the event?" or "what's happening day 1 at the conference?": For example *a list of companies in a certain space*, a colleague's *take-aways from a conference*, or a *handout* describing the detailed conference program for attendees. This is the rare case. 
    * **Pitch**: A pitch runs best on tension and resolution; the logic is problem -> stakes -> solution -> proof -> ask. Examples include: *investor pitches*, *full investor decks*, *sales decks*, and *funding applications*.
    * **Decision / recommendation**: the answer usually comes first (think a single SCR slide), then the options considered, the criteria and/or evidence, data and arguments, then things like risks, and finally what the user needs from the audience. *Board and committee papers* fit here, or decision material such as "Which CRM should we choose?" or "Should we bid on the proposal even if it is a little bit outside our core competence?".
    * **Plan**: *Key question:* how do we reach the goal? *Intro:* Current situation and the gap, stakes. *The plan's components:* such as required activities/work packages, milestones, deliverables, go/no-go gates, timeline, resources, risks. Examples: *Project plans or kickoffs*, *research proposals*, *work proposals or tenders*.
    * **Story**: the order is time: what happened, what went wrong, what we learned. Examples: *Case studies*.
    * **Explainer**: the order is what the learner needs first: concept, example, practice, recap.
  
    * Be flexible when structuring. The above are just examples. They don't show you how to do it for *this* presentation, only how it *can* be done in general. Find known patterns and *adapt* them to what works for *this* kind of deck and its purpose. You can even structure different sections according to different principles. The key is *purpose*.
    * Strive to always structure the presentation around a single question (optionally broken down into sub-questions), even if that question is not stated directly. The question decides what goes in the presentation and what doesn't, and keeps the presentation feeling relevant to the audience.

* Structure the deck: in the storyboard canvas, replace the [Storyboard] placeholder with the sections that best suit the deck and the background material, and list under each section the key elements that belong there: data, facts, arguments, existing and potential figures, charts, illustrations, and so on. Don't be limited by how facts, data, quotes, and ideas are represented in the background material. Think freely about how it *should* ideally be represented in a PowerPoint deck to be both accessible and create the visual impact needed. Does the background material have rich raw data that could be turned into charts? Does it describe a process in words that would be better communicated as an artefact of some kind? Does it list activities with dates as text rather than as a Gantt chart? *Don't be limited by current representation!* 
  * Don't be afraid to include elements that are currently missing but *could* easily be filled. Mark what is missing clearly in the storyboard, for example [tbd] for a number. Don't comment further.
  * Vary element types: use charts, images, process diagrams, text and so on.
  * *Never* specify that something should be laid out in a certain way. Add no positions, sizes, formatting, fonts or other such requirements. Just content and element type (and enough info to create the element).
  * An example rough structure exists as a resource of this skill: 'example-slide-structure.md'.
  * You are not structuring individual slides at this point.

**Checkpoint #2:** Have the user review the rough structure, and iterate with the user until they are happy with it.

* Create the full storyboard: 
  * For each section, think deeply about how to structure its proposed content into concrete slides so that the section serves its purpose perfectly.
  * Each slide should have *one clear purpose* in the deck. Demarcation is key. If two neighbouring slides have the same purpose, the only valid reason is that there is too much content to put in one. Likewise, make sure no slide holds content that serves two different purposes; if one does, split it into two. Note whether each slide is claim-led, number-led, diagram-led or image-led, or something else (text-based?).
  * Don't be afraid to editorialize heavily at this step. A proposed piece of content in the rough outline that doesn't seem to fit into the story anymore can safely be removed, and likewise, add in anything that you now discover to be missing or able to strengthen the story. *Don't invent data or facts*. But you *can* use placeholders if you know something exists but don't have access to it, if something can reasonably easily be established through desk research, or if the existence of that piece of info/data would significantly strengthen the deck. Make such placeholders clear by using tags like [TBD], [Needs data] and so on.
  * Give each slide an action headline: the analytical conclusion, not the topic. Usually ≤14 words; two lines only when the idea genuinely requires it. Strong: "Digital channels account for most of the satisfaction gap." Weak: "Customer satisfaction by channel."
  * On a 'corpus' slide, you only *very rarely* need to state the implication of the slide's information in a *dedicated takeaway bar or box* (also called a key takeaway box, kicker box or "so-what box"). Readers can draw simple conclusions: present the data, finding or fact, and let the action headline speak for it.
  * Use common PowerPoint parlance to describe slide content, like "difference arrow", "Marimekko chart" or "Harvey balls".
  * An example finished storyboard exists as a resource of this skill: 'example-storyboard.md'.
  
* QA
  * Launch a humanizer sub-agent to fix the language of the storyboard, and adopt its changes.
  * Look over the finished storyboard and decide whether anything could be improved.

* Deliver the storyboard to the user. Once the user is satisfied, a natural next step is to create the slides with the Immaculate Slide Designer skill.

## Workflow for restructuring or tightening the content of an existing deck

* Follow the same workflow as for a new deck, except:
  * The original deck is part of the background material, together with everything else.
  * If the original deck was clearly made from background material you don't have, ask the user to provide it. Do this in a normal chat message, before 'Checkpoint #1'.
  * At 'Checkpoint #1', ask the user whether to restructure the entire deck or just a part of it.
    * Work only within the scope agreed with the user.
  * Within that scope, restructure the slides from scratch. Normally the scope is the entire deck.

""",
    "tool_names": [],
}
