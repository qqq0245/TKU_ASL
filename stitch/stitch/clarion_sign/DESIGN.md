# Design System Strategy: The Empathetic Lens

## 1. Overview & Creative North Star
This design system is built upon the North Star of **"The Empathetic Lens."** In designing a Sign Language Identification Tool, we are not just building an interface; we are creating a bridge for human communication. This requires a "tool-like" precision combined with an editorial soul.

To move beyond the generic "SaaS dashboard" aesthetic, this system utilizes **Soft Minimalism.** We break the traditional grid through intentional asymmetry—using large, high-contrast typography to anchor the eye while allowing secondary elements to breathe in vast, open white space. The experience should feel like a premium medical instrument: high-stakes, hyper-legible, and calmingly simple.

## 2. Colors & Tonal Depth
The palette is rooted in a "High-Contrast Light" philosophy. We use whites and grays not as empty space, but as structural elements.

### Color Roles
*   **Primary (`#0058be`):** Reserved strictly for the "Critical Path"—starting a scan or confirming an identification. 
*   **Surface Hierarchy:** We utilize `surface` (`#f7f9fb`) for the global canvas and `surface-container-lowest` (`#ffffff`) for interactive cards to create a natural, "floating" lift.
*   **Status Indicators:** Purpose-driven accents:
    *   **Success (`#22C55E`):** Recognition confirmed.
    *   **Warning (`#F59E0B` / `tertiary`):** Low light or processing.
    *   **Error (`#ba1a1a`):** Gesture not recognized or camera blocked.

### The "No-Line" Rule
**Explicit Instruction:** Prohibit the use of 1px solid borders for sectioning or containment. Boundaries must be defined solely through background color shifts. For example, a `surface-container-low` section sitting on a `surface` background provides all the definition needed without the visual "noise" of lines.

### Signature Textures & Glassmorphism
To elevate the "tool" feel, use **Glassmorphism** for floating overlays (e.g., the real-time translation bubble). Apply a semi-transparent `surface` color with a `20px` backdrop-blur. This ensures the user never loses the context of the camera feed while reading text. For primary CTAs, use a subtle linear gradient from `primary` to `primary_container` to add a tactile, "pressable" depth.

## 3. Typography: The Editorial Voice
We use a high-contrast pairing to ensure maximum accessibility and a premium feel.

*   **Display & Headlines (Lexend):** A geometric sans-serif designed for legibility. Use `display-lg` (3.5rem) for the identified word/letter to provide immediate visual feedback. 
*   **Body & Labels (Public Sans):** A neutral, "government-grade" typeface for instructions and metadata.

**Hierarchy as Identity:** The typography scale is aggressive. By setting a `headline-lg` instruction next to a `body-md` description, we create an editorial rhythm that guides the user’s eye without the need for icons or arrows.

## 4. Elevation & Depth
In this system, depth is a functional tool, not a decoration.

*   **The Layering Principle:** Depth is achieved by stacking surface tiers.
    *   *Level 0:* `surface` (Background)
    *   *Level 1:* `surface-container-low` (Secondary content areas)
    *   *Level 2:* `surface-container-lowest` (Primary interactive cards)
*   **Ambient Shadows:** For floating elements like tooltips or action sheets, use "Ambient Shadows." These must be extra-diffused: `box-shadow: 0 12px 40px rgba(25, 28, 30, 0.06)`. This mimics natural light and keeps the UI feeling light and airy.
*   **The "Ghost Border" Fallback:** If a container requires more definition (e.g., on low-quality displays), use the `outline_variant` token at **15% opacity**. Never use a 100% opaque border.

## 5. Components

### The "Big Button" (Primary Action)
*   **Visuals:** `primary` background, `on_primary` text.
*   **Radius:** `xl` (1.5rem) or `full` for a friendly, approachable feel.
*   **Padding:** Use generous vertical padding (`1.5rem`) to ensure a massive hit target for accessibility.

### Large Content Cards
*   **Visuals:** `surface-container-lowest` background. No borders.
*   **Radius:** `xl` (1.5rem).
*   **Layout:** Forbid the use of divider lines. Use vertical white space (from the spacing scale, typically `2rem`) to separate a header from its body text.

### Status Chips
*   **Visuals:** Use `secondary_container` for neutral states. For active status, use high-saturation backgrounds (Success/Warning/Error) with high-contrast text.
*   **Behavior:** Chips should be "chunky" and easy to tap, utilizing the `md` (0.75rem) roundedness scale.

### The Vision Feed (Unique Component)
The camera viewport should have an `xl` corner radius. Use a `surface_variant` "Ghost Border" (20% opacity) to frame the feed. Overlays (like skeletal hand tracking) should use `primary_fixed_dim` for high visibility against skin tones.

### Input Fields
*   **Visuals:** `surface-container-high` background. 
*   **States:** On focus, transition the background to `surface-container-lowest` and add a `2px` `primary` "Ghost Border" (30% opacity).

## 6. Do's and Don'ts

### Do:
*   **Do** use `display-lg` for the "Identification Result"—it is the most important piece of data.
*   **Do** prioritize "Breathing Room." If a screen feels crowded, increase the spacing rather than shrinking the text.
*   **Do** use tonal shifts (e.g., `surface` to `surface-container-low`) to group related information.

### Don't:
*   **Don't** use 1px solid black or dark gray borders. It breaks the "Soft Minimalism" aesthetic.
*   **Don't** use "tiny text." The minimum font size for any instruction is `label-md` (0.75rem), but `body-lg` (1rem) is the preferred baseline.
*   **Don't** use complex animations. Transitions should be subtle fades or "spring" slides (200ms-300ms) to maintain the feeling of a professional tool.