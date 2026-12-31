# Load Character Views From Immich

Loads every view of a character at once, by its ID. The views are found by their tags:
`front_6315`, `left_6315`, `back_6315` and `right_6315` are the character `6315`.

## Inputs
- **character_id**: the ID, not case-sensitive. **▾ choose character** lists the ones in your Immich.
- **max_megapixels**: scales the images down. 0 = original size.
- **server**: which Immich server, from Settings > Gadzoinks.

## Outputs
- `front`, `left`, `back`, `right`: one image each. Left and right are the character's own.
- `other_views`: left, back and right in one batch, without any that don't exist.
- `sheet`: the original character sheet (tag `sheet_6315`).
- `views_found`: which views there are, such as `front, left, back`.

## With Meshy
*Meshy Multi-View (My Key)*: connect `front` and `other_views` to the inputs of the same names.

ComfyUI's own *Meshy: Multi-Image to Model*: connect `front` to the first image input and `other_views` to the second. That works with or without
a right view.

## Missing views
Nodes connected to a view that doesn't exist are skipped. An unknown ID, or no front view, is an error.
