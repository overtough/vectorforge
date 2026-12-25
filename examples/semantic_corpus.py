"""Original short documents for the semantic search demo.

Every topic has a couple of documents so a semantic query has real distractors
to choose between; no document text is copied from an external source.
"""

# (id, text)
DOCUMENTS: list[tuple[str, str]] = [
    # vector search / machine learning
    (
        "hnsw",
        "A navigable small-world graph links each vector to a few close neighbours, adding long-range "
        "shortcuts on sparse upper layers. Search enters at the top, then greedily descends toward the "
        "query through denser layers, touching only a small fraction of the collection while still "
        "finding most true nearest neighbours.",
    ),
    (
        "quantization",
        "Product quantization splits a vector into short slices and replaces each slice with the index "
        "of its nearest centroid. Distances are then approximated from compact lookup tables, cutting "
        "memory use dramatically at the cost of some accuracy.",
    ),
    (
        "embeddings",
        "An embedding maps a sentence, photograph or product into a dense list of numbers so that items "
        "used in comparable situations end up close together in one shared geometric space. Nearby "
        "points represent related meaning.",
    ),
    (
        "backprop",
        "Neural networks learn by computing how a loss changes with respect to every weight, then nudging "
        "each weight in the direction that reduces the error. Repeating this over many small batches "
        "gradually fits the network.",
    ),
    (
        "overfitting",
        "When a model memorizes quirks of its training sample instead of the underlying pattern, it does "
        "brilliantly on old examples and poorly on new ones. More data, simpler models and weight "
        "penalties all narrow the gap.",
    ),
    # cooking
    (
        "bread",
        "A living mixture of flour and water is kept bubbling by wild yeast and lactic acid bacteria. "
        "Regular feeding with fresh flour lets the microbes produce carbon dioxide, which puffs the "
        "mixture up and holds air pockets. This is why a loaf gets its airy crumb and why bakers feed "
        "their culture every day.",
    ),
    (
        "gluten",
        "Proteins in wheat flour form stretchy strands when hydrated and worked. Those strands trap gas "
        "bubbles and give baked goods their chewy texture and structure.",
    ),
    (
        "coffee",
        "Espresso is brewed by forcing hot water at high pressure through finely ground beans for about "
        "thirty seconds. Grind size, dose and water temperature all shift the balance between sourness "
        "and bitterness.",
    ),
    (
        "caramelized_onions",
        "Cooking chopped onions slowly in fat for forty minutes drives off their water and triggers "
        "browning reactions. The sharp raw pieces turn sweet, soft and jammy.",
    ),
    (
        "food_safety",
        "Keeping cooked food between four and sixty degrees Celsius for hours lets bacteria multiply "
        "quickly. Chilling leftovers promptly and reheating them thoroughly limits the risk of food "
        "poisoning.",
    ),
    # space
    (
        "night_sky",
        "If the universe were infinitely old and evenly filled with stars, every line of sight would "
        "eventually end on a glowing stellar surface, so the whole heavens would blaze like the sun. "
        "Observations show a cosmic background that is far dimmer, which tells us the cosmos has a "
        "finite age.",
    ),
    (
        "black_holes",
        "When a massive star exhausts its fuel, gravity can crush its core into a region so dense that "
        "nothing, not even light, escapes its pull. Astronomers infer these objects from hot swirling "
        "disks and from shadows cast against glowing gas.",
    ),
    (
        "mars_rover",
        "A six-wheeled laboratory crawls across red dust, drilling rocks and baking soil samples to look "
        "for chemical signs that ancient lakes could have supported microbes.",
    ),
    (
        "moon_landing",
        "On 20 July 1969, two astronauts descended to the lunar surface in a fragile lander while a third "
        "orbited above. The mission returned rock samples and proved that humans could work on another "
        "world.",
    ),
    (
        "rockets",
        "A rocket carries its own oxidizer, so it can burn fuel where there is no air. Most of its mass "
        "at launch is propellant, and staging discards empty tanks to make the rest lighter.",
    ),
    # sports
    (
        "marathon",
        "Distance runners store and burn carbohydrate at very high rates in the final hour. Many swallow "
        "energy gels and sports drinks so their muscles do not run out of fuel before the finish line.",
    ),
    (
        "cricket",
        "The batter watched the seam of the ball and timed a cover drive through the gap in the field. A "
        "single run spared their team from needing a boundary off the final delivery.",
    ),
    (
        "swimming",
        "Competitive swimmers shave body hair and wear low-drag suits, but most speed comes from a "
        "streamlined body position, a strong kick and catching the water efficiently with each pull.",
    ),
    # everyday science
    (
        "sleep",
        "During deep sleep the brain replays the day's experiences and consolidates them into long-term "
        "memory. Keeping a regular schedule helps this nightly maintenance happen at the right time.",
    ),
    (
        "fridge",
        "A heat pump moves warmth from the cold compartment to the coils at the back, dumping it into the "
        "room. That is why the outside of the cabinet feels hot while the food inside stays chilled.",
    ),
    (
        "vaccines",
        "A harmless fragment or weakened version of a germ teaches the immune system to recognize the "
        "invader. If the real pathogen appears later, memory cells respond much faster.",
    ),
    (
        "coral",
        "Tiny animals called polyps build limestone skeletons that grow into huge reefs. They depend "
        "largely on algae living in their tissues for food and are harmed when warmer oceans make them "
        "expel those algae.",
    ),
    # history
    (
        "aqueducts",
        "Roman engineers carried water across valleys in gently sloping channels supported by rows of "
        "stone arches. Gravity did the work, and most of the aqueduct ran underground to keep the supply "
        "clean.",
    ),
    (
        "printing_press",
        "In the 1450s a goldsmith combined a screw press with movable metal letters and oil-based ink. "
        "Books could then be copied cheaply, spreading ideas far faster than scribes could.",
    ),
    (
        "silk_road",
        "Caravans of camels carried silk, spices and paper across Central Asia, linking Chinese markets "
        "with Mediterranean cities. Ideas and religions travelled the same routes as goods.",
    ),
    (
        "wayfinding",
        "Pacific islanders crossed open ocean using the direction and rhythm of swells, the flight paths "
        "of seabirds and the positions of stars, with no instruments or charts. Each voyage was planned "
        "around seasonal winds.",
    ),
]

# Demo queries. Each shares no content word with its target document, so
# exact-token keyword matching cannot retrieve the right answer; the pretrained
# model still does so by meaning.
QUERIES: list[str] = [
    "What makes bread rise?",
    "Why is the night sky dark?",
    "How can a computer tell that two pictures mean the same thing?",
    "How did people find islands before maps and compasses existed?",
]
