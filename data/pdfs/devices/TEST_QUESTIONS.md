# Test questions for the device manuals

Ingest the three PDFs in this folder in the **devices** domain first (the default):

```
python run_stage1.py --pdf-dir data/pdfs/devices --domain devices
```

- `aquawash7_washer_manual.pdf` — washing machine error codes E21, E10, E35, Ub, E60, parts, safety
- `nimbus_x2_router_guide.pdf` — router LED codes, slow Wi-Fi, Smart Connect, reboots, factory reset
- `volta14_laptop_service_guide.pdf` — laptop overheating, charging, swollen battery, beep codes

The manuals are synthetic, for fictional products, written for testing; they are
not real product documentation. Regenerate them with `python data/pdfs/devices/make_manuals.py`.
Two facts **link the documents**: washer error E60 is caused by the router's
Smart Connect setting, and the laptop's CH-65 charger also powers the router.
The same questions, with reference answers, are in `evaluation/testset_devices.json`.

---

## 1. `vector_only` — descriptions

| Question | Expected answer | Source |
|---|---|---|
| What components does the AquaWash 7 have? | Drum, door lock, drain pump, drain filter, water inlet valve, control board, Wi-Fi module | washer manual |
| eco 40-60 takes forever is that normal | Yes, up to 3 h 30 min is normal; Quick 30 is faster | washer manual |
| What does a factory reset on the Nimbus X2 erase? | All settings, including the Wi-Fi name and password | router guide |

## 2. `hybrid_single` — one relationship hop

| Question | Expected answer | Graph relation |
|---|---|---|
| washer says E10?? | Tap closed, low pressure, blocked inlet filter screen, or faulty inlet valve | `INDICATES` |
| What does a blinking red LED on the Nimbus X2 mean? | No internet on the WAN port: loose cable, modem needs restart, provider outage | `INDICATES` |
| Which tools do I need to replace the drain pump? | Phillips PH2 and Torx T20 screwdrivers | `REQUIRES_TOOL` |
| volta 14 3 beeps black screen | RAM not detected (loose module): reseat it | `INDICATES`, `RESOLVES` |

## 3. `hybrid_multi` — two or more hops

| Question | Expected answer | Path |
|---|---|---|
| My washer shows E21 and won't drain: why, and how do I fix it? | Clogged drain filter → clean it; then check the hose; then replace pump DP-21 | ErrorCode → Cause → Fix → Part |
| laptop gets really hot and shuts off, what do i do and what do i need | Dust in fan/vents → compressed air + Phillips #0; hard surface; Balanced mode; safety steps first | Problem → Cause → Fix → Tool / SafetyWarning |
| Safety steps before cleaning the drain filter, and how often? | Unplug, taps off, let cool 2 h; monthly cleaning prevents E21 | Fix → SafetyWarning; Fix → PREVENTS → E21 |
| E60 during Wi-Fi setup with a Nimbus X2: cause and router change? | 2.4 GHz-only module + Smart Connect → turn off Smart Connect | **crosses washer + router documents** |
| Volta won't charge: which charger, and does it work for the router? | CH-65 (≥ 45 W needed); also compatible with the Nimbus X2 | **crosses laptop + router documents** |
| Why does the Nimbus X2 reboot randomly, and which setting prevents it? | Underpowered adapter, blocked vents, old firmware → Auto-update | Problem → Cause; Setting → PREVENTS |

## 4. `gds_augmented` — graph algorithms

| Question | What it exercises |
|---|---|
| What connects error E60 to Smart Connect? | Shortest path across two documents |
| Which cause is behind the most problems? | PageRank over the device graph |
