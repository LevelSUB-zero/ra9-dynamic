"""
Expanded keyword vocabularies for intent/gating signals.

Supports runtime extension via optional JSON file to exceed 300+ per category
without inflating the codebase. Set env SMARTNN_KEYWORDS_PATH or place
`ra9/meta/smartnn/keywords_extra.json` with keys: creative, emotional,
strategy, logic (each a list of strings).
"""

# NOTE: These lists can be extended or replaced by loading from a config file.

CREATIVE_KEYWORDS = [
    "story","poem","write","creative","imagine","fiction","narrative","art","lyric","metaphor",
    "analogy","character","plot","worldbuild","prose","dialogue","verse","haiku","sonnet","novella",
    "fantasy","sci-fi","science fiction","mystery","thriller","romance","drama","satire","humor",
    "parable","allegory","myth","legend","fairy tale","fable","pitch","tagline","slogan","hook",
    "brainstorm","ideate","invent","design","compose","illustrate","paint","draw","sketch","describe",
    "imagery","symbol","motif","theme","aesthetic","creative brief","logline","scene","screenplay",
    "script","monologue","dialog","narrator","voice","tone","style","poetic","lyrical","evocative",
    "muse","whimsy","whimsical","playful","fantastical","dream","dreamlike","surreal","abstract",
    "original","novel","innovative","inventive","fresh","unexpected","twist","remix","mashup",
    "reinterpret","reimagine","prompt","art prompt","visualize","concept art","cover art","album art",
    "character sheet","lore","backstory","origin","mythos","world lore","setting","landscape",
    "architecture","creature","monster","npc","hero","villain","antagonist","protagonist","ally",
    "mentor","quest","journey","odyssey","epic","saga","chronicle","ballad","ode","elegy","pastoral",
    "free verse","rhyme","alliteration","assonance","consonance","cadence","rhythm","meter","beat",
    "melody","harmony","chord","lyrics","chorus","bridge","hook line","riff","solo","improv",
    "improvisation","jam","compose music","songwriting","arrange","orchestrate","orchestration",
    "cinematic","cinema","film","movie","short film","animation","animated","anime","manga","comic",
    "graphic novel","panel","frame","storyboard","animatic","thumbnail","thumbnailing","sketchbook",
    "calligraphy","typography","font","lettering","logo","branding","poster","flyer","zine","pamphlet",
    "brochure","pamphlet","cover","dust jacket","blurb","epigraph","epilogue","prologue","cliffhanger",
    "trope","archetype","hero’s journey","three-act","beat sheet","save the cat","character arc",
    "motivation","conflict","resolution","denouement","subplot","b-plot","c-plot","premise","what if",
    "moodboard","palette","colorway","composition","rule of thirds","silhouette","gesture","pose",
    "anatomy","perspective","vanishing point","negative space","texture","brushwork","line art",
    "ink","watercolor","gouache","oil","acrylic","digital painting","photobash","kitbash","collage",
    "mixed media","concept","conceptual","speculative","ideation","idea generation","creative strategy",
    "style transfer","remix culture","fanart","AU","headcanon","canon","non-canon","crossover","fusion",
    "microfiction","flash fiction","drabble","vignette","prompt crafting","creative constraints",
    "limitation","randomizer","plot generator","poetry generator","story seed","writing prompt"
]

EMOTIONAL_KEYWORDS = [
    "feel","emotion","mood","empathy","anxious","anxiety","depressed","sad","happy","joy","anger",
    "fear","surprise","disgust","love","hate","grief","loss","stress","stressed","worried","worry",
    "nervous","excited","calm","relaxed","tired","burnout","overwhelmed","lonely","isolation","envy",
    "jealousy","guilt","shame","pride","gratitude","compassion","forgiveness","resentment","bitterness",
    "trust","distrust","attachment","avoidant","secure","anxious attachment","boundary","boundaries",
    "assertive","assertiveness","conflict","argument","fight","relationship","breakup","divorce","dating",
    "friendship","family","parenting","child","teen","adolescent","communication","active listening",
    "validation","self-esteem","self-worth","confidence","self-doubt","imposter syndrome","motivation",
    "procrastination","habits","behavior change","cognitive distortions","CBT","mindfulness","meditation",
    "breathing","grounding","somatic","therapy","therapist","counseling","coping","cope","coping skills",
    "trigger","triggered","PTSD","panic","panic attack","phobia","sleep","insomnia","dreams","nightmare",
    "anger management","emotional regulation","regulate","window of tolerance","resilience","resilient",
    "burnout recovery","self-care","self compassion","self-love","journaling","gratitude journal",
    "affirmation","positive psychology","hope","optimism","pessimism","realistic","acceptance",
    "ACT","values","meaning","purpose","ikigai","life purpose","goals","goal setting","fear of failure",
    "fear of success","shame spiral","rumination","catastrophize","catastrophizing","reframing",
    "reframe","thought record","exposure","desensitization","habit stacking","identity-based habits",
    "boundary setting","people pleasing","codependency","attachment style","love language","confide",
    "vent","support","peer support","support group","helpline","hotline","suicidal ideation","crisis",
    "safety plan","emotion wheel","feelings wheel","journaling prompts","emotional literacy","EQ",
    "emotional intelligence","self-awareness","self regulation","social skills","empathy training"
]

STRATEGY_KEYWORDS = [
    "strategy","plan","planning","roadmap","milestone","OKR","KPI","goal","objective","north star",
    "prioritize","prioritization","RICE","ICE","MoSCoW","tradeoff","decision","decision tree","matrix",
    "SWOT","risk","mitigation","contingency","fallback","budget","resourcing","staffing","timeline",
    "deadline","Gantt","critical path","PERT","milestones","sprint","agile","scrum","kanban","lean",
    "retrospective","standup","backlog","grooming","estimation","story points","triage","roadmapping",
    "initiative","program","portfolio","product","market","segmentation","positioning","pricing",
    "growth","growth loop","activation","retention","churn","LTV","CAC","payback","cohort","funnel",
    "conversion","AB test","experiment","hypothesis","evaluation","success criteria","metric",
    "sensitivity analysis","what-if","scenario","forecast","model","simulation","optimization",
    "allocate","allocation","resource plan","capacity","utilization","bottleneck","throughput",
    "pareto","leverage","outsourcing","in-house","buy vs build","risk appetite","governance","policy",
    "compliance","audit","quality","QA","SLA","SLO","SLI","incident","postmortem","RCA","runbook",
    "playbook","checkpoint","gate","stage gate","stakeholder","alignment","brief","charter","RFP",
    "proposal","business case","ROI","NPV","IRR","break-even","unit economics","pricing model",
    "bundling","discount","promo","channel","partner","ecosystem","platform","flywheel","moat",
    "competitive","benchmark","position","differentiation","blue ocean","lean canvas","business model",
    "OKR review","quarterly plan","annual plan","5-year plan","milestone review","retro"
]

LOGIC_KEYWORDS = [
    "calculate","solve","compute","explain","derive","proof","prove","theorem","lemma","corollary",
    "+","-","*","/","=","integral","derivative","limit","series","sum","product","matrix",
    "vector","dot","cross","eigenvalue","eigenvector","determinant","rank","probability","bayes",
    "likelihood","prior","posterior","expectation","variance","std","normal","gaussian","binomial",
    "poisson","markov","chain","state","transition","graph","tree","dfs","bfs","shortest path",
    "dijkstra","astar","dp","dynamic programming","greedy","backtracking","complexity","big o",
    "np-hard","np-complete","p vs np","approximation","heuristic","constraint","optimization",
    "linear program","integer program","sat","satisfiability","logic","predicate","propositional",
    "truth table","tautology","contradiction","implication","equivalence","inference","resolution",
    "unification","lambda","recursion","induction","invariant","loop invariant","termination",
    "correctness","soundness","completeness","consistency","coherence","axiom","rule","rewrite",
    "algebra","calculus","geometry","topology","number theory","combinatorics","set theory",
    "category","group","ring","field","lattice","graph theory","algorithm","data structure",
    "hash","map","dictionary","trie","suffix array","heap","priority queue","stack","queue",
    "search","sort","binary search","merge sort","quick sort","counting sort","radix sort",
    "divide and conquer","memoization","tabulation","proof by contradiction","contrapositive","cases",
    "pigeonhole","inclusion-exclusion","probabilistic method","game theory","nash","equilibrium"
]

# Optional runtime extension from JSON file
def _load_extra_keywords() -> None:
    import os, json
    path = os.getenv("SMARTNN_KEYWORDS_PATH")
    if not path:
        # Default location next to this file
        base_dir = os.path.dirname(__file__)
        path = os.path.join(base_dir, "keywords_extra.json")
    try:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        def _merge(dst: list, src_key: str):
            extra = data.get(src_key) or []
            if not isinstance(extra, list):
                return
            # Merge and dedupe while preserving order
            seen = set(dst)
            for x in extra:
                if isinstance(x, str) and x not in seen:
                    dst.append(x)
                    seen.add(x)
        _merge(CREATIVE_KEYWORDS, "creative")
        _merge(EMOTIONAL_KEYWORDS, "emotional")
        _merge(STRATEGY_KEYWORDS, "strategy")
        _merge(LOGIC_KEYWORDS, "logic")
    except Exception:
        # Fail silently – fallback to built-ins
        return

_load_extra_keywords()


