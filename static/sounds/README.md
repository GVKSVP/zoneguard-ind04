# Spoken alert sounds

Short computer-made voice messages. They are ordinary mp3 files, so they play without internet.

**A native speaker should check the Hindi and Telugu wording and pronunciation before real use. This has not been done yet.**

| File | Language | Sentence | English meaning | Voice |
|---|---|---|---|---|
| `en_robot.mp3` | English | Danger. Person in the robot zone. Please move out now. | same | Kristin |
| `en_forklift.mp3` | English | Warning. Person very close to a forklift. | same | Kristin |
| `en_helmet.mp3` | English | Please wear your helmet. | same | Kristin |
| `en_vest.mp3` | English | Please wear your safety vest. | same | Kristin |
| `en_camera.mp3` | English | Camera view is blocked. Please check the camera. | same | Kristin |
| `en_approach.mp3` | English | Stop. The robot is running. Please do not go further. | same | Kristin |
| `hi_robot.mp3` | Hindi | खतरा है! रोबोट ज़ोन में कोई व्यक्ति है। कृपया तुरंत बाहर निकलिए। | There is danger! There is a person in the robot zone. Please come out immediately. | Kokoro `hf_alpha` |
| `hi_forklift.mp3` | Hindi | सावधान। एक व्यक्ति फोर्कलिफ्ट के बहुत पास है। | Careful. A person is very close to the forklift. | Kokoro `hf_alpha` |
| `hi_helmet.mp3` | Hindi | कृपया अपना हेलमेट पहनिए। | Please wear your helmet. | Kokoro `hf_alpha` |
| `hi_vest.mp3` | Hindi | कृपया अपनी सेफ्टी जैकेट पहनिए। | Please wear your safety jacket (vest). | Kokoro `hf_alpha` |
| `hi_camera.mp3` | Hindi | कैमरे के सामने रुकावट है। कृपया कैमरा चेक कीजिए। | Something is blocking the camera. Please check the camera. | Kokoro `hf_alpha` |
| `hi_approach.mp3` | Hindi | रुकिए! रोबोट चल रहा है। कृपया आगे मत जाइए। | Stop! The robot is running. Please do not go further. | Kokoro `hf_alpha` |
| `te_robot.mp3` | Telugu | ప్రమాదం. రోబోట్ జోన్‌లో ఒక వ్యక్తి ఉన్నారు. దయచేసి వెంటనే బయటకు రండి. | Danger. There is a person in the robot zone. Please come out immediately. | Piper `google`, speaker `tef_05691` |
| `te_forklift.mp3` | Telugu | జాగ్రత్త. ఫోర్క్‌లిఫ్ట్‌కు చాలా దగ్గరగా ఒక వ్యక్తి ఉన్నారు. | Careful. A person is very close to the forklift. | Piper `google`, speaker `tef_05691` |
| `te_helmet.mp3` | Telugu | దయచేసి మీ హెల్మెట్ పెట్టుకోండి. | Please put on your helmet. | Piper `google`, speaker `tef_05691` |
| `te_vest.mp3` | Telugu | దయచేసి మీ సేఫ్టీ జాకెట్ వేసుకోండి. | Please put on your safety jacket (vest). | Piper `google`, speaker `tef_05691` |
| `te_camera.mp3` | Telugu | కెమెరాకు ఏదో అడ్డుగా ఉంది. దయచేసి కెమెరాను చెక్ చేయండి. | Something is blocking the camera. Please check the camera. | Piper `google`, speaker `tef_05691` |
| `te_approach.mp3` | Telugu | ఆగండి. రోబోట్ పనిచేస్తోంది. దయచేసి ముందుకు వెళ్ళకండి. | Stop. The robot is working. Please do not go ahead. | Piper `google`, speaker `tef_05691` |

## Credits and licences (checked 2026-12-19)

The voices ran on our own computer. No online speech service was used, and neither the engines nor the voice models are included in this project.

| Used for | What | Licence |
|---|---|---|
| English voice | [Piper voice `en_US-kristin-medium`](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/kristin/medium/MODEL_CARD), by [Bryce Beattie](https://brycebeattie.com/files/tts/), from LibriVox recordings | Dataset: public domain. Voice collection: MIT |
| Hindi voice | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad, voice `hf_alpha` | Apache-2.0 |
| Telugu voice | [Piper voice `te_IN-google-medium`](https://huggingface.co/rhasspy/piper-voices/blob/main/te/te_IN/google/medium/MODEL_CARD), from Google's [OpenSLR 66 Telugu recordings](https://www.openslr.org/66/) | Dataset: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Voice collection: MIT |
| Engine (English, Telugu) | [Piper 1.9.2](https://github.com/OHF-Voice/piper1-gpl) | GPL-3.0-or-later (covers the program) |
| Engine (Hindi) | [kokoro-onnx 0.6.1](https://github.com/thewh1teagle/kokoro-onnx) | MIT |

To be on the safe side, treat the six `te_*.mp3` files as **CC BY-SA 4.0**: keep this credit and share changed versions under the same licence. Changes made here: new sentences spoken by the voice model, silence trimmed, loudness adjusted, saved as mp3.
