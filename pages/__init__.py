"""Streamlit page modules for EduPredict AI."""

import streamlit as st


def render_placeholder_page(
    title: str,
    description: str,
    planned_capabilities: tuple[str, ...],
) -> None:
    """Render a consistent placeholder view for an upcoming page module.

    Args:
        title: Display title for the page.
        description: Short summary of the module's responsibility.
        planned_capabilities: Bullet list of features scheduled for this module.
    """
    st.title(title)
    st.info(
        "This module is currently a scaffold placeholder and will be "
        "implemented in an upcoming development milestone."
    )
    st.markdown(f"**Module Purpose:** {description}")
    st.markdown("**Planned Capabilities:**")
    for item in planned_capabilities:
        st.markdown(f"- {item}")
