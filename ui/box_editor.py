"""Local canvas editor; images/labels are data, never interpolated into executable HTML."""

import base64
from pathlib import Path

import streamlit as st

from core.labels import LABEL_CLASSES

_component = st.components.v2.component(
    "chipinspect_box_editor",
    html='<div><label>Tool <select id="tool"><option value="draw">Draw box</option><option value="move">Select / move</option></select></label> <label>Defect <select id="label"></select></label> <button id="remove">Remove selected</button> <button id="clear">Clear boxes</button><p id="status"></p><canvas id="canvas" aria-label="Defect box annotation canvas"></canvas></div>',
    css="canvas{max-width:100%;height:auto;touch-action:none;border:1px solid #68798d;background:#101923}button,select{margin:4px;padding:6px}p{font-size:13px}",
    js=(Path(__file__).with_name("box_editor.js")).read_text(),
)


def box_editor(image, initial, key):
    state = st.session_state.get(key, {})
    boxes = state.get("boxes", initial)
    selected = state.get("selected_index", -1)
    result = _component(
        key=key,
        data={
            "image": "data:image/png;base64," + base64.b64encode(image).decode(),
            "boxes": boxes,
            "classes": LABEL_CLASSES,
            "selected_index": selected,
            "tool": state.get("tool", "draw"),
        },
        default={"boxes": initial, "selected_index": -1, "tool": "draw"},
        on_boxes_change=lambda: None,
        on_selected_index_change=lambda: None,
        on_tool_change=lambda: None,
    )
    return result.boxes if result.boxes is not None else initial
