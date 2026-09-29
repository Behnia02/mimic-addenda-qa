# Modality mapping — rules and review log

**File:** `config/modality_map.json` (exam name → modality group, 922 exam names).
**Status:** first review and independent technical review completed on 2026-09-29. Ambiguous classifications and remaining taxonomy judgements are documented below.
Used by `01_build_dataset.py`; with this file present, the build reports `modality map: reviewed`.

## How the mapping was made

- Starting point: the rule-based draft of the build script (`modality_map_draft.json`).
- Every exam name was reviewed, most frequent first. The mapping was based primarily on the exam name. Ambiguous high-volume entries were additionally checked against their internal exam codes. CPT metadata was too sparse to provide reliable confirmation. No outcome information or addendum rates were used, so the grouping was not tuned to the outcome.
- The de-identified exam name is not part of the mapping; those reports get `unknown` automatically.

## Group rules

| Group | Contains | Rule for borderline cases |
|---|---|---|
| `xray` | plain radiographs incl. portable, O.R. single views, bone densitometry | a portable film that checks a line/tube position (e.g. "CHEST PORT. LINE PLACEMENT", "ABD PORT LINE/TUBE PLACEMENT") is `xray`, not a procedure |
| `ct` | CT incl. CTA, CT perfusion, cardiac CT, CT colonography, CT fistulogram | CT-*guided* procedures → `intervention` |
| `mr` | MR incl. MRA, MRV, MRCP, MR enterography, MR spectroscopy, clinic brain protocols (tumour, seizure, MS), incomplete/failed MR | MR-guided procedures → `intervention` |
| `ultrasound` | ultrasound incl. Doppler/duplex, obstetric US, breast US, non-invasive vascular-lab studies | US-guided procedures → `intervention` |
| `mammography` | screening / diagnostic mammography, tomosynthesis, CAD, specimen and post-procedure mammograms | needle localisation and biopsies → `intervention` |
| `fluoroscopy` | contrast studies (swallow, UGI, enema, cystogram, HSG), contrast injections through an **existing** tube/catheter, intra-operative fluoroscopy without radiologist, ERCP images | a new access / placement / therapy → `intervention` |
| `intervention` | image-guided procedures: biopsy, FNA, drainage, aspiration, injection, arthrogram, line/port/catheter/tube placement or exchange, angiography/venography, embolisation, ablation, fiducial markers | **procedure beats the guiding modality** |
| `nuclear_medicine` | nuclear medicine / PET | no exam name remains in this group (the only candidate was an MR protocol) |
| `other` | administrative / non-imaging entries (planning services, research, fees, repeat/follow-up requests, 3D post-processing without modality, outside films) | should stay small |
| `unknown` | de-identified exam name | assigned by the build, not part of the map |

## Effect on report counts

| Group | Draft | Reviewed |
|---|---:|---:|
| `xray` | 1,164,923 | 1,136,328 |
| `ct` | 480,524 | 481,381 |
| `mr` | 161,404 | 162,878 |
| `ultrasound` | 262,622 | 293,250 |
| `mammography` | 82,697 | 82,611 |
| `fluoroscopy` | 29,316 | 29,937 |
| `nuclear_medicine` | 245 | 0 |
| `intervention` | 78,269 | 81,656 |
| `other` | 9,935 | 1,894 |

Counts exclude exam names with < 10 reports; `unknown` (25,576 reports) is not affected.

## Changes compared with the draft (70 exam names)

| Reports | Exam name | Draft | Reviewed | Reason |
|---:|---|---|---|---|
| 26374 | PELVIS, NON-OBSTETRIC | xray | **ultrasound** | non-obstetric pelvic ultrasound (standard US exam name, CPT 76856); 93 % outpatient in DU 6.4b |
| 4114 | ART EXT (REST ONLY) | other | **ultrasound** | non-invasive arterial extremity study (vascular lab, Doppler-based) |
| 2839 | INJ/ASP MAJOR JT W/FLUORO | fluoroscopy | **intervention** | joint injection/aspiration = procedure (procedure beats guiding modality) |
| 1386 | CARDIAC STRUCTURE/MORPH, 3D, FUNCTION | ultrasound | **ct** | wording matches cardiac CT for structure/morphology/function (CPT 75572) |
| 973 | CMR P/PGD/PERIPHERAL IV AND 3ML NS FLUSH | other | **mr** | CMR = cardiac MR (IV/flush for contrast MR) |
| 963 | ART EXT (REST&EXERCISE) | other | **ultrasound** | non-invasive arterial extremity study (vascular lab) |
| 740 | RETROGRADE UROGRAPHY (FILMS ONLY) IN CYSTO | xray | **fluoroscopy** | retrograde urography = contrast study |
| 603 | CT RFA LIVER 1 OR MORE | ct | **intervention** | radiofrequency ablation = procedure |
| 370 | CHOLANGIOGRAPHY VIA EXISTING CATHETER | intervention | **fluoroscopy** | contrast study through existing catheter (no new access) |
| 361 | SHOULDER ARTHROGRAM W MR | xray | **intervention** | arthrogram = contrast injection into joint (procedure) |
| 342 | CV LINE PLCT IN OR (CHEST FLUORO & SGL VIEW) NO RADIOLOGIST | intervention | **fluoroscopy** | intra-operative fluoroscopy without radiologist (same rule as other '... FLUORO WITHOUT RADIOLOGIST') |
| 323 | T-TUBE CHOLANGIO (POST-OP) | intervention | **fluoroscopy** | T-tube cholangiogram = contrast study through existing tube |
| 294 | INJ/ASP INTERMED JT W/FLUORO | fluoroscopy | **intervention** | joint injection/aspiration = procedure |
| 294 | OUTSIDE FILMS READ ONLY | xray | **other** | outside images, modality unknown |
| 292 | FISTULOGRAM/SINOGRAM | intervention | **fluoroscopy** | fistulogram/sinogram = diagnostic contrast study |
| 279 | SPINE FLOURO (KEEL) | xray | **fluoroscopy** | spine fluoroscopy |
| 270 | CHOLANGIOGRAM,IN OR W FILMS | intervention | **fluoroscopy** | intra-operative cholangiogram (imaging support, procedure by surgeon) |
| 245 | BTCPS SPECTRO & PERF TUMOR CLINIC PROTOCOL | nuclear_medicine | **mr** | brain tumour clinic protocol with MR spectroscopy & perfusion |
| 244 | CHEST U.S. | xray | **ultrasound** | chest ultrasound (known draft error) |
| 200 | ART EXT SGL LEVEL | other | **ultrasound** | non-invasive arterial extremity study (vascular lab) |
| 196 | INJ NEPHROSTOMY/PYLOSTOMY | intervention | **fluoroscopy** | contrast injection through existing nephrostomy |
| 192 | INJ CHOLANGIOGRAM EXISTING ACC | intervention | **fluoroscopy** | contrast study through existing access |
| 180 | TRANSF EPID;LUMBAR/SAC SGL LEV | other | **intervention** | transforaminal epidural injection = procedure |
| 163 | CHALNAGIOGRAPHY VIA EXISTING CATHETER | intervention | **fluoroscopy** | contrast study through existing catheter |
| 155 | CHEST FLUORO WITHOUT RADIOLOGIST | xray | **fluoroscopy** | chest fluoroscopy |
| 153 | SCPGD-SEIZURE CLINIC PROTOCOL W&W/O CONTRAST | other | **mr** | seizure clinic brain protocol with/without contrast (MR protocol) |
| 149 | NJX PX NFROSGRM &/URTRGRM | intervention | **fluoroscopy** | nephrostogram/ureterogram through existing access |
| 139 | 1SR ORDER BRANCH VENOUS SYSTEM | other | **intervention** | selective venous catheterisation |
| 127 | CHEST FLUORO WITHOUT RADIOLOGIST IN O.R. | xray | **fluoroscopy** | chest fluoroscopy |
| 126 | ARTHROGRAM,SHOULDER | xray | **intervention** | arthrogram = procedure |
| 126 | ABD PORT LINE/TUBE PLACEMENT 1 EXAM PORT | intervention | **xray** | portable abdomen X-ray to check line/tube position (like CHEST PORT. LINE PLACEMENT) |
| 121 | CYBER-INS INTRA ABDOMINAL/PELVIC | other | **intervention** | CyberKnife fiducial marker insertion |
| 120 | WRIST ARTHROGRAM W MR | xray | **intervention** | arthrogram = procedure |
| 119 | ART EXT (REST ONLY) PORT | other | **ultrasound** | non-invasive arterial extremity study (vascular lab), portable |
| 119 | HIP ARTHROGRAM W MR | xray | **intervention** | arthrogram = procedure |
| 116 | MSB-MS CLINIC BRAIN PROTOCOL W&W/O CONTRAST | other | **mr** | MS clinic brain protocol with/without contrast (MR protocol) |
| 115 | ABD PORT LINE/TUBE PLACEMENT 1 EXAM | intervention | **xray** | abdomen X-ray to check line/tube position |
| 115 | PERC TX EXTREMITY PSA | other | **intervention** | percutaneous pseudoaneurysm treatment |
| 114 | HOULIHAN MAMMO NEEDLE LOCALIZATION LEFT | mammography | **intervention** | pre-operative needle localisation = procedure |
| 111 | CHEST FLUORO | xray | **fluoroscopy** | chest fluoroscopy |
| 109 | INJ/EVAL ANY GI TUBE, ALL INCL. | other | **fluoroscopy** | contrast evaluation of an existing GI tube |
| 109 | FLUORO S&I PERC VERTEBRO/KYPHOPLASTY | fluoroscopy | **intervention** | vertebroplasty/kyphoplasty = procedure |
| 109 | SCAPULA RIGHT | other | **xray** | scapula radiograph |
| 105 | SCAPULA LEFT | other | **xray** | scapula radiograph |
| 102 | HOULIHAN MAMMO NEEDLE LOCALIZATION RIGHT | mammography | **intervention** | pre-operative needle localisation = procedure |
| 94 | THRMBC/NFS DIAL CIRC W TBA | other | **intervention** | thrombectomy of dialysis circuit |
| 93 | CYBER-INS MARKER LIVER | other | **intervention** | CyberKnife fiducial marker insertion |
| 86 | FNA, ANY LOCATION | other | **intervention** | fine-needle aspiration = procedure |
| 80 | CAD SCREENING | other | **mammography** | computer-aided detection for mammography |
| 76 | NASAL/OROGASTRC TUBE PLMT, PRO FEE ONLY | other | **intervention** | nasal/orogastric tube placement (same as naso-intestinal tube placement) |
| 75 | CYBER-INS INTRA-THORACIC | other | **intervention** | CyberKnife fiducial marker insertion |
| 74 | CT FISTULOGRAM S&I | intervention | **ct** | CT fistulogram = CT with contrast through fistula |
| 67 | CYBER-INS MARKER LUNG/PLEURA | other | **intervention** | CyberKnife fiducial marker insertion |
| 66 | BIL ENDOSCOPY | other | **intervention** | biliary endoscopy = procedure |
| 50 | CAD DIAGNOSTIC | other | **mammography** | computer-aided detection for mammography |
| 45 | 2ND ORDER OR> VENOUS SYSTEM | other | **intervention** | selective venous catheterisation |
| 41 | 1SR ORDER THOR/BRACHIOCEPHALIC | other | **intervention** | selective catheterisation |
| 23 | ANTEGRADE UROGRAPHY | other | **fluoroscopy** | antegrade urography = contrast study |
| 23 | EXTREM UNILAT VENOGRAPHY | other | **intervention** | catheter venography (same rule as angiography) |
| 22 | TUBE CHOLANGIOGRAM | intervention | **fluoroscopy** | tube cholangiogram = contrast study through existing tube |
| 13 | MR BREAST CLIP PLCMT | mr | **intervention** | MR-guided breast clip placement |
| <10 | ADD'L 2ND/3RD ORDER | other | **intervention** | selective catheterisation (additional order) |
| <10 | VENOUS SAMPLING | other | **intervention** | venous sampling via catheter |
| <10 | ART VENEOUS SHUNT | other | **intervention** | AV shunt study/intervention (catheter-based) |
| <10 | CAROTID/CEREBRAL BILAT | other | **intervention** | carotid/cerebral catheter angiography |
| <10 | HEPATIC VENOGRAM WITH PRESSURES | other | **intervention** | hepatic venogram with pressures (catheter-based) |
| <10 | PERC TRANHEP PORTOGRAPHY WITH PRESSURES | other | **intervention** | transhepatic portography with pressures (catheter-based) |
| <10 | DILATE BILIARY DICT/AMPULLA | other | **intervention** | biliary dilation = procedure |
| <10 | RADIOPHARMTHERAPY BY INTRA ADMIN | other | **intervention** | intra-arterial radiopharmaceutical therapy (catheter-based) |
| <10 | CT CHANGE PERCUTANEOUS TUBE | ct | **intervention** | percutaneous tube change = procedure |

## Open decisions for the team (please confirm or change)

1. **Breast ultrasound** (e.g. "UNILAT BREAST US …", ~16,400 reports) — kept in `ultrasound`. Alternative: a `breast_imaging` view together with mammography.
2. **"PELVIS, NON-OBSTETRIC"** (26,374 reports) — moved to `ultrasound`. The name alone does not say "US", but it is the standard name of the non-obstetric pelvic ultrasound and fits its outpatient profile (DU 6.4b). Worth a quick check of a few reports locally.
3. **"ART EXT (…)"** vascular-lab studies (~5,400 reports) — moved to `ultrasound`; they may be pressure/plethysmography measurements rather than imaging. Alternative: `other`.
4. **"CARDIAC STRUCTURE/MORPH, 3D, FUNCTION"** (1,386 reports) — moved to `ct` (wording of the cardiac CT code); could also be echocardiography. Check a few reports locally.
5. **"STROKE PROTOCOL (BRAIN W/O)"** (252 reports) — left in `other`: CT or MR is not clear from the name.
6. **Bone densitometry** (~4,000 reports) — kept in `xray`; it is a very different workflow (no diagnostic report in the usual sense). Alternative: `other`.
7. **ERCP by GI unit** — kept in `fluoroscopy` (radiology only reads the images; the procedure is done by gastroenterology). Same logic for "… FLUORO WITHOUT RADIOLOGIST" and hip nailing in the O.R.
8. **Incomplete / failed MR studies** — kept in `mr`. Alternative: `other`.
9. `nuclear_medicine` is now empty → keep the group (harmless) or remove it from `allowed_groups`.

## Side observation for the build script

"79 UNRELATED PROCEDURE/SERVICE DURING POSTOPERATIVE PERIOD" (17 reports as main exam) is a billing modifier written without the leading "-". The line classification (`^\s*-\s*\w`) does not catch it; it is mapped to `other`. Negligible, but the modifier pattern could be extended.
