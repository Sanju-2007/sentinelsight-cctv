# Dataset & Annotation Guide (Phase 5 Preparation)

## Initial Object Classes

- `PERSON`
- `BAG`
- `BACKPACK`
- `PRODUCT`
- `SHELF`
- `BOX`
- `DOOR`
- `CHECKOUT_COUNTER`

## Initial Action Classes (Observable Actions Only)

- `WALKING`
- `PICKING_UP_ITEM`
- `PUTTING_ITEM_BACK`
- `SHELF_INTERACTION`
- `MOVING_ITEM_TOWARDS_BAG`
- `ENTERING_RESTRICTED_ZONE`
- `LEAVING_OBJECT`
- `FALLING`
- `PHYSICAL_ALTERCATION`

## Responsible Collection Rules

1. Collect only authorized, consented, or staged footage. Never commit raw CCTV recordings to Git.
2. Keep observable action labels separate from incident conclusions (`possible_item_concealment` is an event-engine output, not a raw frame label).
3. Include ample normal shopping/warehouse footage alongside unusual interactions to measure and minimize false positives per camera-hour.
4. Use CVAT-compatible XML/COCO/JSON export formats inside `training/annotations/` (weights and raw videos remain gitignored).
