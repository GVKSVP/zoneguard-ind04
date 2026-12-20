// Sends one small picture at a time to Python and waits for the answer before sending the next one.
const PATIENCE = 10000; // milliseconds; after this time without an answer the next picture is sent
const OFF = ["Put on your helmet and vest", "Then start the camera and stand in front of it."];
const FAILED = {
  NotAllowedError: ["The camera is blocked", "Allow the camera for this page in the browser, then start again. Or use the page Photo check."],
  NotFoundError: ["No camera found", "Connect a camera, then start again. Or use the page Photo check."],
  NotReadableError: ["The camera is busy", "Close the other program that uses the camera, then start again."],
  Other: ["The camera cannot be opened", "Check the camera and open this page with https. Or use the page Photo check."],
};
const gates = new WeakMap();

export default function ({ parentElement, data, setTriggerValue, setStateValue }) {
  let gate = gates.get(parentElement);
  if (!gate) gates.set(parentElement, (gate = start(parentElement)));
  gate.send = (photo) => setTriggerValue("photo", photo);
  gate.tell = (on) => setStateValue("on", on);
  gate.answer(data);
  return () => { gate.gone = true; gate.stop(); gates.delete(parentElement); };
}

function start(root) {
  const $ = (q) => root.querySelector(q), video = $("video"), canvas = $("canvas"), off = $(".off"), button = $("button");
  const css = getComputedStyle($(".gate")), gate = { number: 0 };
  const COLOUR = { PROBLEM: [css.getPropertyValue("--stop"), "#fff"], CHECK: [css.getPropertyValue("--warn"), "#0e1215"], OK: ["#fff", "#0e1215"] };
  let stream = null, waiting = null;

  function say([title, help]) { $(".off b").textContent = title; $(".help").textContent = help; }

  function snap() {
    if (!stream) return;
    if (!video.videoWidth) { waiting = setTimeout(snap, 200); return; }
    const scale = Math.min(640 / video.videoWidth, 1), small = document.createElement("canvas");
    small.width = video.videoWidth * scale; small.height = video.videoHeight * scale;
    small.getContext("2d").drawImage(video, 0, 0, small.width, small.height);
    gate.number += 1;
    gate.send({ number: gate.number, jpeg: small.toDataURL("image/jpeg", 0.8).split(",")[1] });
    waiting = setTimeout(snap, PATIENCE);
  }

  function box(g, person, i, several) {
    const [x1, y1, x2, y2] = person.box, left = canvas.width - x2, [colour, ink] = COLOUR[person.state];
    g.strokeStyle = colour; g.lineWidth = 4; g.strokeRect(left, y1, x2 - x1, y2 - y1);
    if (!several) return;
    g.fillStyle = colour; g.fillRect(left - 2, y1 - 2, 34, 38);
    g.fillStyle = ink; g.font = "600 26px Barlow, sans-serif"; g.textAlign = "center"; g.fillText(i + 1, left + 15, y1 + 26);
  }

  gate.answer = (data) => {
    if (!stream || !data || data.number !== gate.number || data.number === gate.drawn) return;
    gate.drawn = data.number;
    [canvas.width, canvas.height] = data.size;
    (data.people || []).forEach((p, i, all) => box(canvas.getContext("2d"), p, i, all.length > 1));
    clearTimeout(waiting);
    waiting = setTimeout(snap, 150);
  };

  gate.stop = (why = OFF) => {
    clearTimeout(waiting);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null; video.srcObject = null; canvas.width = canvas.width; off.hidden = false;
    say(why); button.textContent = "Start the camera"; button.className = "";
  };

  button.onclick = async () => {
    if (stream) { gate.stop(); gate.tell(false); return; }
    button.disabled = true;
    try {
      const opened = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 960, facingMode: "user" }, audio: false });
      if (gate.gone) { opened.getTracks().forEach((t) => t.stop()); return; } // the page was left in the meantime
      stream = opened;
      stream.getVideoTracks()[0].onended = () => { gate.stop(["The camera has stopped", "Connect it again, then start the camera."]); gate.tell(false); };
      video.srcObject = stream; await video.play();
      off.hidden = true; button.textContent = "Stop the camera"; button.className = "on";
      gate.tell(true);
      snap();
    } catch (error) {
      gate.stop(FAILED[error.name] || FAILED.Other);
    } finally {
      button.disabled = false;
    }
  };
  say(OFF);
  return gate;
}
