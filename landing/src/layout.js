// Layout facts shared by the scripts that draw behind the text (pipeline.js, plates3d.js). They must match style.css.

// "Stacked" = the picture sits above the text (upright phones and tablets). Otherwise they sit side by side, also on a phone
// held sideways. The same query is written in style.css (search for STACKED).
const STACKED = "(max-width: 560px), (max-width: 1100px) and (max-aspect-ratio: 1/1)";
export const isStacked = () => window.matchMedia(STACKED).matches;

// Height of the fixed header once the page has scrolled (.top.scrolled): nothing may be drawn under it.
export const HEAD = 68;

// Where the feature screen stands, as a fraction of the width. The 3D logo of the intro glides to the same place.
export const panelCentre = (width) => (isStacked() ? 0.5 : width < 861 ? 0.72 : 0.64);

// Big monitors: the intro stands a little above the middle. The same query is written in style.css (search for LARGE).
const LARGE = "(min-width: 1700px) and (min-height: 860px) and (min-aspect-ratio: 1/1)";
export const isLarge = () => window.matchMedia(LARGE).matches;
