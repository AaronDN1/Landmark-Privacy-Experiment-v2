# MUCT landmark layout (for this project)

## Dataset mapping

| Field | Meaning |
|--------|---------|
| Filename `iSSSLC-GG` | `i` + 3-digit subject `SSS` + lighting `L` + camera `C` + gender code |
| Mirrored rows | Prefix `ir` (excluded by default to avoid duplicate geometry) |
| Image path | `{dataset}/{camera}/{name}.jpg` |
| Annotations | `landmarks/muct76-opencv.csv` — OpenCV pixels, `(0,0)` = unavailable |
| `tag` column | Subject-related tag in CSV (e.g. `0000` for person `000`) |

**Identity** is the three-digit subject code (`000`–`624` ranges per lighting cohort in the MUCT paper).

Cameras **b** and **c** include legitimately unavailable landmarks behind the nose; this app defaults to cameras **a, d, e**.

## 76 points vs dlib/iBUG 68

MUCT indices **0–67** follow the **FGnet / XM2VTS** scheme (STASM `land.hpp` names). They are **not** reordered to match dlib’s iBUG 68-point convention.

Indices **68–75** are four extra points around each eye (eight total). **There are no ear landmarks** in MUCT.

The experiment’s automatic sequence uses a **verified 68-point subset** — exactly indices `0–67` each once, released in the nested order defined in `landmark_privacy/muct/landmark_order.py`.

## Terms of use

MUCT is distributed for **academic** research. Confirm your organization’s policy before workplace use. **Do not embed MUCT photos in public web pages or reports** (see dataset README); this application keeps images local.

## References

- Milborrow, Morkel, Nicolls, *The MUCT Landmarked Face Database* (PRASA 2010)
- [MUCT site](https://www.milbo.org/muct/)
- [Repository](https://github.com/StephenMilborrow/muct)