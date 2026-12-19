# Sources and credits

Project: PPE and robot-zone monitor (problem IND04).
All links were checked on **2026-12-19**, unless a row says otherwise.

How to read this file: a number is listed in section 1 only if we opened the source and found it there. Things we could not confirm are in section 2. Please do not put those on a slide.

## 1. Facts for the slides

### Fact 1. Factory deaths and injuries in India (slide 1)

- **Claim:** In 2023, India's registered factories reported 1,090 fatal and 2,949 non-fatal injuries.
- **Also in the same table:** 334,914 registered factories and 19,155,458 people employed.
- **Year of the data:** 2023
- **Publisher:** DGFASLI, Ministry of Labour & Employment, Government of India. *Standard Reference Note 2024*, Table 8(c), printed page 84.
- **URL:** https://dgfasli.gov.in/public/Admin/Cms/AllPdf//685e62eb37da23.32721872.pdf
- **Quote (2023 table row, yearly % changes left out):** "2023 334914 19155458 975 1090 2949 4039". The columns are year, registered factories, employment, dangerous occurrences, fatal, non-fatal, total injuries.
- **Say this too:** The real total is higher. The note says these places sent no data for 2023: "Daman and Diu & Dadra and Nagar Haveli, Himachal Pradesh, Punjab, Uttar Pradesh and West Bengal". Only registered factories are counted.

### Fact 2. Moving machinery is a major cause of factory deaths in India (slide 1 or 3)

- **Claim:** "Machinery moved by mechanical power" is linked to 1,231 deaths and 9,386 non-fatal injuries in India's registered factories over ten years.
- **Year of the data:** 2014 to 2023, added together
- **Publisher:** DGFASLI, same report as Fact 1, printed page 93.
- **URL:** https://dgfasli.gov.in/public/Admin/Cms/AllPdf//685e62eb37da23.32721872.pdf
- **Quote:** "fatal (1,231), non-fatal (9,386), and dangerous occurrences (1,276), indicating a pervasive risk area requiring continuous engineering and procedural controls."
- **Say this too:** This covers all powered machinery. It is **not** a count of robot accidents.

### Fact 3. Size of Indian manufacturing (slide 1 or 5)

- **Claim:** The Annual Survey of Industries 2024-25 estimates 266,931 factories, of which 218,543 were in operation, with 2.10 crore people engaged.
- **Year of the data:** 2024-25
- **Publisher:** National Statistics Office, Ministry of Statistics and Programme Implementation (MoSPI).
- **URL:** https://www.mospi.gov.in/uploads/latestReleases/latest_release_1790768522303_b1ee6ba9-c9d3-481a-b30e-45a24c7f3729_PIB_Note_ASI_2024-25_English.pdf
- **Quote:** "from 1.96 crore in ASI 2023-24 to 2.10 crore in 2024-25 with a growth of 7.19%." The factory counts are in Table 3: "Factories in operation ... 218,543".
- **Say this too:** Do not mix this with the factory count in Fact 1. The two sources count different things in different years.

### Fact 4. Robots are growing fast in India (slide 1 or 5)

- **Claim:** India installed almost 10,500 industrial robots in 2025, up 15%, and ranked sixth in the world.
- **Year of the data:** 2025
- **Publisher:** International Federation of Robotics (IFR), *World Robotics 2026*.
- **URL:** https://ifr.org/ifr-press-releases/news/five-million-robots-now-operate-in-factories-globally
- **Quote:** "India installed almost 10,500 units in 2025 - up 15%, claiming sixth place worldwide, behind Germany."
- **Exact figure:** 10,487 units, in the [IFR foreword PDF](https://ifr.org/img/worldrobotics/Foreword_WR_2026_-_Industrial_Robots.pdf): "India, an emerging economy, successfully continued building up robot automation capabilities in general manufacturing sectors (10,487 units, +15%)."
- **Say this too:** These are new robots in one year, not all robots working in India.

### Fact 5. Robots have killed workers (slide 1 or 3)

- **Claim:** A US government study found 41 robot-related deaths in the United States from 1992 to 2017.
- **Year of the data:** 1992 to 2017
- **Publisher:** NIOSH, part of the US Centers for Disease Control and Prevention.
- **URL:** https://www.cdc.gov/niosh/robotics/about/index.html
- **Quote:** "A NIOSH analysis identified 41 robot-related fatalities in the U.S. between 1992-2017."
- **Say this too:** This is US data. We found no official count for India.

### Fact 6. Injured workers were often not wearing PPE (slide 1 or 3)

- **Claim:** US OSHA reviewed reports on eye, face, foot, head and hand injuries. In those cases, PPE was not being worn most of the time.
- **Year of the data:** Published 6 April 1994. The page does not clearly date the reports it reviewed.
- **Publisher:** US Occupational Safety and Health Administration (OSHA), *Personal Protective Equipment for General Industry*, final rule.
- **URL:** https://www.osha.gov/laws-regs/federalregister/1994-04-06
- **Quote:** "Personal protective equipment was not being worn the vast majority of the time;"
- **Say this too:** This is old US evidence about injured workers only. It is not about all workers, and the page gives no percentage for helmets.

### Fact 7. Network load of streaming video (slide 3 or 5)

- **Claim:** One camera maker lists 4 Mbps for each 1080p camera using H.264.
- **Year of the data:** Page dated 17 August 2026
- **Publisher:** Reolink (camera manufacturer). This is a company guide, not an official standard.
- **URL:** https://reolink.com/blog/ip-camera-bandwidth-calculation/
- **Quote (table row):** "2MP (1920*1080) 4 Mbps per camera". The same page also says "around 2-4 Mbps (megabits per second) for a single camera stream" at 30 frames per second.
- **Say this too:** Real use depends on the scene, frame rate and camera settings. An edge device can send small alerts instead of constant video. Use our own measured numbers for our device.

## 2. What we looked for but could not verify

Do not use these as facts.

| What we wanted | What happened |
|---|---|
| "Only 16% of workers with head injuries wore hard hats" (or "84% did not") | We found it only on training websites. We did not find the original US Bureau of Labor Statistics report. |
| Helmet or PPE non-use rate in Indian factories | No official figure found. |
| Number of robot injuries or deaths in India | No official figure found. |
| Total number of robots working in India | We found yearly installations only. |
| Share of the 41 US robot deaths caused by a moving robot or during maintenance | Search results show figures, but the study's page refused our request, so we did not open it. |
| Bitrate tables from Hikvision and Sony | Hikvision returned a script page instead of the document, and Sony refused our request. Axis's bitrate paper opened, but we found no typical 1080p figure in it. |
| Price of streaming or storing video | No figure checked. |
| Market size for PPE or video analytics | Left out on purpose. These are estimates by private firms. |

## 3. Legal background in India

**This is general information, not legal advice. A factory should ask a qualified person before using the system.**

### Safety law

**The Occupational Safety, Health and Working Conditions Code, 2020 is in force.** The Labour Ministry's notification S.O. 5321(E) "appoints the 21st day of November, 2025 as the date on which the provisions of the said Code, shall come into force."
Source: https://www.labour.gov.in/static/uploads/2025/12/68ed1ca2d97e2849c07e9972370577b6.pdf

The text of the Code is here: https://dgfasli.gov.in/public/Admin/Cms/AllPdf/OSH_Gazette.pdf

| Topic | What the source says |
|---|---|
| Employer's duty | Section 6(1)(a): the employer shall "ensure that workplace is free from hazards which cause or are likely to cause injury or occupational disease to the employees". |
| Safe machines and systems | Section 6(2)(a): duties include "plant and systems of work in the workplace that are safe and without risk to health". |
| Protective equipment | Section 82(d) lets the government make rules on "protective equipment and clothing" for dangerous operations. A [government release of 11 December 2025](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2202249) says "employers must provide and maintain PPE (personal protective equipment) such as helmets, gloves, respirators, and goggles". |
| Central rules | PRS Legislative Research, an independent body, says the Central Rules, 2026 "were notified on May 8, 2026": https://prsindia.org/billtrack/the-occupational-safety-health-and-working-conditions-central-rules-2026. We did not open the rules themselves. |

**What about the Factories Act, 1948?** Section 143(1) of the Code lists this Act among the laws it repeals. Section 143(3) keeps actions and rules made under the old laws in force where they do not conflict with the Code, until the Central Government repeals them. State rules may differ, so check the rules for the factory's own state.

The old Act is still useful background, because it shows that these duties are not new:

- **Section 7A:** the occupier must ensure, "so far as is reasonably practicable, the health, safety and welfare of all workers while they are at work in the factory."
- **Section 21:** dangerous parts of machinery "shall be securely fenced by safeguards of substantial construction".
- **Section 35:** states may require "effective screens or suitable goggles" for some work.

Source: https://www.hrylabour.gov.in/staticdocs/labourActpdfdocs/The_FactoriesAct.pdf (Haryana Labour Department copy)

**Robots:** A word search found no mention of "robot" in the Code or in this copy of the Factories Act. The general machine safety duties above are the closest match. Do not say that Indian law names robot zones.

**Safe wording for a slide:** "Indian law makes the employer responsible for a safe workplace. Our tool supports checks. It does not replace machine guards, safety interlocks or a safety officer, and it does not prove legal compliance."

### Privacy: Digital Personal Data Protection (DPDP) Act, 2023

- Section 2(t) says personal data is "any data about an individual who is identifiable by or in relation to such data". A camera image in which a worker can be recognised may therefore be personal data.
- Section 7(i) lists use "for the purposes of employment or those related to safeguarding the employer from loss or liability" as a possible lawful use without consent. Whether this covers a given camera system is a legal question. Do not assume that it does.
- Section 8(5) requires "reasonable security safeguards to prevent personal data breach".
- Section 8(7) requires data to be erased when it is no longer needed, unless a law requires it to be kept.

Act: https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf

**Timing:** The DPDP Rules, 2025 are in the Gazette dated 13 November 2025. They start in stages. Rule 1(4) says: "Rules 3, 5 to 16, 22 and 23 shall come into force eighteen months after the date of publication". That means about May 2027, so these rules have not started yet. The Act's own sections also start in stages. We did not open that separate notification, so check it before giving dates for the Act.

Rules: https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf

**Good practice for any site that uses this:** tell workers about the cameras, collect only what is needed, keep images for a short time, limit who can see them, and do not add face recognition.

## 4. Credits: data, models and tools

### Data

| Item | Credit and link | Licence | How we used it |
|---|---|---|---|
| Construction-PPE Dataset | Ultralytics team, November 2026. https://docs.ultralytics.com/datasets/detect/construction-ppe | CC BY 4.0 | 1,000 human-collected and generated images, 12 classes. **Our changes:** kept 6 classes; shrank photos to a maximum of 1280 px; made our own 100-photo test part from the training part; cut out people to make synthetic clips. |
| SH17 | https://github.com/ahmadmughees/SH17dataset | CC BY-NC-SA 4.0 (non-commercial) | Considered, **not used**. |
| Mendeley PPE | https://data.mendeley.com/datasets/zkzghjvpn2 | CC BY 4.0 | Considered, **not used**. The site requires a manual download. |

### Model and software

Each licence was read in the project's own licence file, linked below. These are the files on the project's current main branch. An installed version may differ slightly.

| Item | Link | Licence |
|---|---|---|
| Ultralytics software | [LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | AGPL-3.0, or a paid Enterprise licence |
| YOLO26 pretrained weights | [YOLO26 page](https://docs.ultralytics.com/models/yolo26/) | AGPL-3.0, or a paid Enterprise licence |
| PyTorch | [LICENSE](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style |
| torchvision | [LICENSE](https://github.com/pytorch/vision/blob/main/LICENSE) | BSD 3-Clause |
| ONNX Runtime | [LICENSE](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | MIT |
| OpenCV library | [LICENSE](https://github.com/opencv/opencv/blob/4.x/LICENSE) | Apache-2.0 |
| opencv-python package | [LICENSE.txt](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt) | MIT for the packaging. It also ships OpenCV, FFmpeg and other parts under [their own licences](https://github.com/opencv/opencv-python/blob/4.x/LICENSE-3RD-PARTY.txt). |
| Streamlit | [LICENSE](https://github.com/streamlit/streamlit/blob/develop/LICENSE) | Apache-2.0 |
| streamlit-image-coordinates | [LICENSE](https://github.com/blackary/streamlit-image-coordinates/blob/main/LICENSE) | MIT |
| NumPy | [LICENSE.txt](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD 3-Clause. Some bundled parts have other open licences. |
| pandas | [LICENSE](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | BSD 3-Clause |
| Pillow | [LICENSE](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | MIT-CMU |
| python-pptx | [LICENSE](https://github.com/scanny/python-pptx/blob/master/LICENSE) | MIT |

### What the AGPL-3.0 licence means for us

Ultralytics explains its terms here: https://www.ultralytics.com/license. In plain words, and not as legal advice:

- **For this hackathon:** Ultralytics says projects using its code or models must "Open-source your entire project under AGPL-3.0" or get an Enterprise licence. To follow the free route, our repository should include the AGPL-3.0 licence text and the full source code, scripts, settings and, where applicable, model weights.
- **Our trained model is covered too:** Ultralytics says models you train on your own data are AGPL-3.0 by default. It says this also applies to an exported model, so changing the file to ONNX does not remove the duty.
- **For later commercial use:** selling is possible under AGPL-3.0 if the whole project stays open. For a closed product or a private internal tool, Ultralytics says an Enterprise licence is needed.
- **Another route:** retrain with a detector whose code is under Apache-2.0, such as [D-FINE](https://github.com/Peterande/D-FINE/blob/master/LICENSE) or [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE). We read both licence files. We have not tested either model here. Check the terms of any pretrained weights and their training data separately.
