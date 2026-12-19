// Sends one small picture at a time to Python and waits for the answer before sending the next one.
const COLOUR = { PROBLEM: "#c8102e", CHECK: "#f2b700", OK: "#00703c" };
const gates = new WeakMap();

export default function ({ parentElement, data, setTriggerValue, setStateValue }) {
  let gate = gates.get(parentElement);
  if (!gate) gates.set(parentElement, (gate = start(parentElement)));
  gate.send = (photo) => setTriggerValue("photo", photo);
  gate.tell = (on) => setStateValue("on", on);
  gate.answer(data);
  return () => { gate.stop(); gates.delete(parentElement); };
}

function start(root) {
  const $ = (q) => root.querySelector(q), video = $("video"), canvas = $("canvas"), text = $("p"), button = $("button");
  const gate = { number: 0 };
  let stream = null, waiting = null;

  function snap() {
    if (!stream) return;
    if (!video.videoWidth) { waiting = setTimeout(snap, 200); return; }
    const scale = Math.min(640 / video.videoWidth, 1), small = document.createElement("canvas");
    small.width = video.videoWidth * scale; small.height = video.videoHeight * scale;
    small.getContext("2d").drawImage(video, 0, 0, small.width, small.height);
    gate.number += 1;
    gate.send({ number: gate.number, jpeg: small.toDataURL("image/jpeg", 0.8).split(",")[1] });
  }

  gate.answer = (data) => {
    if (!stream || !data || data.number !== gate.number || data.number === gate.drawn) return;
    gate.drawn = data.number;
    const g = canvas.getContext("2d");
    [canvas.width, canvas.height] = data.size;
    for (const p of data.people) {
      const [x1, y1, x2, y2] = p.box;
      g.strokeStyle = COLOUR[p.state]; g.lineWidth = 4; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
    }
    waiting = setTimeout(snap, 150);
  };

  gate.stop = () => {
    clearTimeout(waiting);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null; video.srcObject = null; canvas.width = canvas.width; text.hidden = false;
    text.textContent = "The camera is off."; button.textContent = "Start the camera";
  };

  button.onclick = async () => {
    if (stream) { gate.stop(); gate.tell(false); return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 960 }, audio: false });
    } catch {
      text.textContent = "The camera could not be opened. Please allow the camera in the browser, or use “Check a photo”.";
      return;
    }
    video.srcObject = stream; await video.play();
    text.hidden = true; button.textContent = "Stop the camera";
    snap();
  };
  return gate;
}
