import cv2

def draw_hud(frame, summary):
    """Render a session-level demographics summary panel in the top-right corner."""
    h, w = frame.shape[:2]
    g = summary["gender"]
    a = summary["age_group"]
    lines = [
        f"Total Visitors : {summary['total']}",
        f"Male: {g['Male']}  Female: {g['Female']}  ?: {g['Unknown']}",
        f"Child: {a['Child']}   Teen: {a['Teenage']}",
        f"Adult: {a['Adult']}   Senior: {a['Senior Citizen']}",
    ]
    panel_w, line_h, margin = 248, 22, 8
    panel_h = len(lines) * line_h + 28
    x0, y0 = w - panel_w - margin, margin

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Header bar
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 18), (0, 160, 220), -1)
    cv2.putText(frame, "SESSION DEMOGRAPHICS", (x0 + 4, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x0 + 6, y0 + 30 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 230, 255), 1)
