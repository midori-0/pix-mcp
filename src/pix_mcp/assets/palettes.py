"""30 curated built-in palettes for pixel art and 2D illustration."""

from __future__ import annotations

from pix_mcp.model import RGBA, PaletteEntry


def _hex(code: str) -> RGBA:
    c = code.lstrip("#")
    if len(c) == 6:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), 255)
    if len(c) == 8:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(c[6:8], 16))
    raise ValueError(f"Invalid hex color: {code!r}")


def _from_hex_list(codes: list[str]) -> list[PaletteEntry]:
    return [PaletteEntry(rgba=_hex(c)) for c in codes]


def _from_named(items: list[tuple[str, str]]) -> list[PaletteEntry]:
    return [PaletteEntry(rgba=_hex(code), name=name) for name, code in items]


PALETTE_PRESETS: dict[str, list[PaletteEntry]] = {
    "pico8": _from_named(
        [
            ("black", "#000000"),
            ("dark_blue", "#1d2b53"),
            ("dark_purple", "#7e2553"),
            ("dark_green", "#008751"),
            ("brown", "#ab5236"),
            ("dark_grey", "#5f574f"),
            ("light_grey", "#c2c3c7"),
            ("white", "#fff1e8"),
            ("red", "#ff004d"),
            ("orange", "#ffa300"),
            ("yellow", "#ffec27"),
            ("green", "#00e436"),
            ("blue", "#29adff"),
            ("lavender", "#83769c"),
            ("pink", "#ff77a8"),
            ("light_peach", "#ffccaa"),
        ]
    ),
    "sweetie16": _from_hex_list(
        [
            "#1a1c2c", "#5d275d", "#b13e53", "#ef7d57",
            "#ffcd75", "#a7f070", "#38b764", "#257179",
            "#29366f", "#3b5dc9", "#41a6f6", "#73eff7",
            "#f4f4f4", "#94b0c2", "#566c86", "#333c57",
        ]
    ),
    "endesga32": _from_hex_list(
        [
            "#be4a2f", "#d77643", "#ead4aa", "#e4a672",
            "#b86f50", "#733e39", "#3e2731", "#a22633",
            "#e43b44", "#f77622", "#feae34", "#fee761",
            "#63c74d", "#3e8948", "#265c42", "#193c3e",
            "#124e89", "#0099db", "#2ce8f5", "#ffffff",
            "#c0cbdc", "#8b9bb4", "#5a6988", "#3a4466",
            "#262b44", "#181425", "#ff0044", "#68386c",
            "#b55088", "#f6757a", "#e8b796", "#c28569",
        ]
    ),
    "db32": _from_hex_list(
        [
            "#000000", "#222034", "#45283c", "#663931",
            "#8f563b", "#df7126", "#d9a066", "#eec39a",
            "#fbf236", "#99e550", "#6abe30", "#37946e",
            "#4b692f", "#524b24", "#323c39", "#3f3f74",
            "#306082", "#5b6ee1", "#639bff", "#5fcde4",
            "#cbdbfc", "#ffffff", "#9badb7", "#847e87",
            "#696a6a", "#595652", "#76428a", "#ac3232",
            "#d95763", "#d77bba", "#8f974a", "#8a6f30",
        ]
    ),
    "resurrect64": _from_hex_list(
        [
            "#2e222f", "#3e3546", "#625565", "#966c6c",
            "#ab947a", "#694f62", "#7f708a", "#9babb2",
            "#c7dcd0", "#ffffff", "#6e2727", "#b33831",
            "#ea4f36", "#f57d4a", "#ae2334", "#e83b3b",
            "#fb6b1d", "#f79617", "#f9c22b", "#7a3045",
            "#9e4539", "#cd683d", "#e6904e", "#fbb954",
            "#4c3e24", "#676633", "#a2a947", "#d5e04b",
            "#fbff86", "#165a4c", "#239063", "#1ebc73",
            "#91db69", "#cddf6c", "#313638", "#374e4a",
            "#547e64", "#92a984", "#b2ba90", "#0b5e65",
            "#0b8a8f", "#0eaf9b", "#30e1b9", "#8ff8e2",
            "#323353", "#484a77", "#4d65b4", "#4d9be6",
            "#8fd3ff", "#45293f", "#6b3e75", "#905ea9",
            "#a884f3", "#eaaded", "#753c54", "#a24b6f",
            "#cf657f", "#ed8099", "#831c5d", "#c32454",
            "#f04f78", "#f68181", "#fca790", "#fdcbb0",
        ]
    ),
    "apollo": _from_hex_list(
        [
            "#172038", "#253a5e", "#3c5e8b", "#4f8fba", "#73bed3", "#a4dddb",
            "#19332d", "#25562e", "#468232", "#75a743", "#a8ca58", "#d0da91",
            "#4d2b32", "#7a4841", "#ad7757", "#c09473", "#d7b594", "#e7d5b3",
            "#341c27", "#602c2c", "#884b2b", "#be772b", "#de9e41", "#e8c170",
            "#241527", "#411d31", "#752438", "#a53030", "#cf573c", "#da863e",
            "#1e1d39", "#402751", "#7a367b", "#a23e8c", "#c65197", "#df84a5",
            "#090a14", "#10141f", "#151d28", "#202e37", "#394a50", "#577277",
            "#819796", "#a8b5b2", "#c7cfcc", "#ebede9",
        ]
    ),
    "gb": _from_named(
        [
            ("darkest", "#0f380f"),
            ("dark", "#306230"),
            ("light", "#8bac0f"),
            ("lightest", "#9bbc0f"),
        ]
    ),
    "gbc": _from_hex_list(
        [
            "#081820", "#346856", "#88c070", "#e0f8d0",
            "#282858", "#5068a8", "#88b0e0", "#e8f0f8",
            "#481820", "#a03038", "#e87858", "#f8d8a8",
        ]
    ),
    "nes": _from_hex_list(
        [
            "#7c7c7c", "#0000fc", "#0000bc", "#4428bc", "#940084", "#a80020",
            "#a81000", "#881400", "#503000", "#007800", "#006800", "#005800",
            "#004058", "#000000", "#bcbcbc", "#0078f8", "#0058f8", "#6844fc",
            "#d800cc", "#e40058", "#f83800", "#e45c10", "#ac7c00", "#00b800",
            "#00a800", "#00a844", "#008888", "#f8f8f8", "#3cbcfc", "#6888fc",
            "#9878f8", "#f878f8", "#f85898", "#f87858", "#fca044", "#f8b800",
            "#b8f818", "#58d854", "#58f898", "#00e8d8", "#787878", "#fcfcfc",
            "#a4e4fc", "#b8b8f8", "#d8b8f8", "#f8b8f8", "#f8a4c0", "#f0d0b0",
            "#fce0a8", "#f8d878", "#d8f878", "#b8f8b8", "#b8f8d8", "#00fcfc",
        ]
    ),
    "c64": _from_named(
        [
            ("black", "#000000"),
            ("white", "#ffffff"),
            ("red", "#68372b"),
            ("cyan", "#70a4b2"),
            ("purple", "#6f3d86"),
            ("green", "#588d43"),
            ("blue", "#352879"),
            ("yellow", "#b8c76f"),
            ("orange", "#6f4f25"),
            ("brown", "#433900"),
            ("light_red", "#9a6759"),
            ("dark_grey", "#444444"),
            ("grey", "#6c6c6c"),
            ("light_green", "#9ad284"),
            ("light_blue", "#6c5eb5"),
            ("light_grey", "#959595"),
        ]
    ),
    "aap64": _from_hex_list(
        [
            "#060608", "#141013", "#3b1725", "#73172d", "#b4202a", "#df3e23",
            "#fa6a0a", "#f9a31b", "#ffd541", "#fffc40", "#d6f264", "#9cdb43",
            "#59c135", "#14a02e", "#1a7a3e", "#24523b", "#122020", "#143464",
            "#285cc4", "#249fde", "#20d6c7", "#a6fcdb", "#ffffff", "#fef3c0",
            "#fad6b8", "#f5a097", "#e86a73", "#bc4a9b", "#793a80", "#403353",
            "#242234", "#221c1a", "#322b28", "#71413b", "#bb7547", "#dba463",
            "#f4d29c", "#dae0ea", "#b3b9d1", "#8b93af", "#6d758d", "#4a5462",
            "#333941", "#422433", "#5b3138", "#8e5252", "#ba756a", "#e9b5a3",
            "#e3e6ff", "#b9bffb", "#849be4", "#588dbe", "#477d85", "#23674e",
            "#328464", "#5daf8d", "#92dcba", "#cdf7e2", "#e4d2aa", "#c7b08b",
            "#a08662", "#796755", "#5a4e44", "#423934",
        ]
    ),
    "pear36": _from_hex_list(
        [
            "#5e315b", "#8c3f5d", "#ba6156", "#f2a65e", "#ffe478", "#cfff70",
            "#8fde5d", "#3ca370", "#3d6e70", "#323e4f", "#322947", "#473b78",
            "#4b5bab", "#4da6ff", "#66ffe3", "#ffffeb", "#c2c2d1", "#7e7e8f",
            "#606070", "#43434f", "#272736", "#3e2347", "#57294b", "#964253",
            "#e36956", "#ffb570", "#ff9166", "#eb564b", "#b0305c", "#73275c",
            "#422445", "#5a265e", "#80366b", "#bd4882", "#ff6b97", "#ffb5b5",
        ]
    ),
    "nyx8": _from_hex_list(
        [
            "#08141e", "#0f2a3f", "#20394f", "#4e495f",
            "#816271", "#997577", "#c3a38a", "#f6d6bd",
        ]
    ),
    "oil6": _from_hex_list(
        ["#fbf5ef", "#f2d3ab", "#c69fa5", "#8b6d9c", "#494d7e", "#272744"]
    ),
    "vinik24": _from_hex_list(
        [
            "#000000", "#6f6776", "#9a9a97", "#c5ccb8",
            "#8b5580", "#c38890", "#a593a5", "#666092",
            "#9a4f50", "#c28d75", "#7ca1c0", "#416aa3",
            "#8d6268", "#be955c", "#68aca9", "#387080",
            "#6e6962", "#93a167", "#6eaa78", "#557064",
            "#9d9f7f", "#7e9e99", "#5d6872", "#433455",
        ]
    ),
    "db16": _from_hex_list(
        [
            "#140c1c", "#442434", "#30346d", "#4e4a4e",
            "#854c30", "#346524", "#d04648", "#757161",
            "#597dce", "#d27d2c", "#8595a1", "#6daa2c",
            "#d2aa99", "#6dc2ca", "#dad45e", "#deeed6",
        ]
    ),
    "endesga16": _from_hex_list(
        [
            "#e4a672", "#b86f50", "#743f39", "#3f2832",
            "#9e2835", "#e53b44", "#fb922b", "#ffe762",
            "#63c64d", "#327345", "#193d3f", "#4f6781",
            "#afbfd2", "#ffffff", "#2ce8f4", "#0484d1",
        ]
    ),
    "endesga64": _from_hex_list(
        [
            "#ff0040", "#131313", "#1b1b1b", "#272727", "#3d3d3d", "#5d5d5d",
            "#858585", "#b4b4b4", "#ffffff", "#c7cfdd", "#92a1b9", "#657392",
            "#424c6e", "#2a2f4e", "#1a1932", "#0e071b", "#1c121c", "#391f21",
            "#5d2c28", "#8a4836", "#bf6f4a", "#e69c69", "#f6ca9f", "#f9e6cf",
            "#edab50", "#e07438", "#c64524", "#8e251d", "#ff5000", "#ed7614",
            "#ffa214", "#ffc825", "#ffeb57", "#d3fc7e", "#99e65f", "#5ac54f",
            "#33984b", "#1e6f50", "#134c4c", "#0c2e44", "#00396d", "#0069aa",
            "#0098dc", "#00cdf9", "#0cf1ff", "#94fdff", "#fdd2ed", "#f389f5",
            "#db3ffd", "#7a09fa", "#3003d9", "#0c0293", "#03193f", "#3b1443",
            "#622461", "#93388f", "#ca52c9", "#c85086", "#f68187", "#f5555d",
            "#ea323c", "#c42430", "#891e2b", "#571c27",
        ]
    ),
    "slso8": _from_hex_list(
        [
            "#0d2b45", "#203c56", "#544e68", "#8d697a",
            "#d08159", "#ffaa5e", "#ffd4a3", "#ffecd6",
        ]
    ),
    "bubblegum16": _from_hex_list(
        [
            "#16171a", "#7f0622", "#d62411", "#ff8426",
            "#ffd100", "#fafdff", "#ff80a4", "#ff2674",
            "#94216a", "#430067", "#234975", "#68aed4",
            "#bfff3c", "#10d275", "#007899", "#002859",
        ]
    ),
    "twilight5": _from_hex_list(
        ["#fbbbad", "#ee8695", "#4a7a96", "#333f58", "#292831"]
    ),
    "zughy32": _from_hex_list(
        [
            "#472d3c", "#5e3643", "#7a444a", "#a05b53", "#bf7958", "#eea160",
            "#f4cca1", "#b6d53c", "#71aa34", "#397b44", "#3c5956", "#302c2e",
            "#5a5353", "#7d7071", "#a0938e", "#cfc6b8", "#dff6f5", "#8aebf1",
            "#28ccdf", "#3978a8", "#394778", "#39314b", "#564064", "#8e478c",
            "#cd6093", "#ffaeb6", "#f4b41b", "#f47e1b", "#e6482e", "#a93b3b",
            "#827094", "#4f546b",
        ]
    ),
    "fantasy24": _from_hex_list(
        [
            "#1f240a", "#39571c", "#a58c27", "#efac28", "#efd8a1", "#ab5c1c",
            "#183f39", "#ef692f", "#efb775", "#a56243", "#773421", "#724113",
            "#2a1d0d", "#392a1c", "#684c3c", "#927e6a", "#276468", "#ef3a0c",
            "#45230d", "#3c9f9c", "#9b1a0a", "#36170c", "#550f0a", "#300f0a",
        ]
    ),
    "arne16": _from_hex_list(
        [
            "#000000", "#9d9d9d", "#ffffff", "#be2633",
            "#e06f8b", "#493c2b", "#a46422", "#eb8931",
            "#f7e26b", "#2f484e", "#44891a", "#a3ce27",
            "#1b2632", "#005784", "#31a2f2", "#b2dcef",
        ]
    ),
    "gameboy_pocket": _from_hex_list(
        ["#181818", "#585858", "#a8a8a8", "#e8e8e8"]
    ),
    "virtual_boy": _from_hex_list(
        ["#000000", "#550000", "#aa0000", "#ff0000"]
    ),
    "cga": _from_hex_list(
        [
            "#000000", "#0000aa", "#00aa00", "#00aaaa",
            "#aa0000", "#aa00aa", "#aa5500", "#aaaaaa",
            "#555555", "#5555ff", "#55ff55", "#55ffff",
            "#ff5555", "#ff55ff", "#ffff55", "#ffffff",
        ]
    ),
    "ega": _from_hex_list(
        [
            "#000000", "#0000a8", "#00a800", "#00a8a8",
            "#a80000", "#a800a8", "#a85400", "#a8a8a8",
            "#545454", "#5454fc", "#54fc54", "#54fcfc",
            "#fc5454", "#fc54fc", "#fcfc54", "#fcfcfc",
        ]
    ),
    "pastel16": _from_hex_list(
        [
            "#2c2a3e", "#5b5270", "#9484a8", "#d6cde2",
            "#fff7f8", "#ffd6e0", "#ffacc7", "#ff85a2",
            "#ffc8a2", "#ffe5a5", "#d4f0b7", "#9ee6cf",
            "#a2d2ff", "#bde0fe", "#cdb4db", "#f2b5d4",
        ]
    ),
    "grayscale16": _from_hex_list(
        [f"#{v:02x}{v:02x}{v:02x}" for v in range(0, 256, 17)]
    ),
}


def list_palette_names() -> list[str]:
    return sorted(PALETTE_PRESETS.keys())


def get_palette_preset(name: str) -> list[PaletteEntry]:
    key = name.strip().lower()
    if key not in PALETTE_PRESETS:
        raise KeyError(
            f"Unknown palette preset {name!r}. Available presets: {list_palette_names()}"
        )
    return [entry.model_copy() for entry in PALETTE_PRESETS[key]]
