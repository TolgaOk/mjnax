// Page steps for check.mjs --steps: change the panel, check the picture follows, and reset.
const panel = viewer.panel;
const keys = Object.keys(JSON.parse(document.getElementById('look').textContent)).sort();
if (Object.keys(panel.state).sort().join() !== keys.join())
  throw new Error("the panel's keys differ from the page's look");
const frame = Math.floor(viewer.frames / 3);
viewer.show(frame);
const before = viewer.png();
for (const [key, value] of [
  ['camera', 'orbit'],
  ['shadows', false],
  ['ao', false],
  ['tone_mapping', 'agx'],
  ['sun_azimuth', -60],
  ['sun_elevation', 30],
  ['zoom', 1.5],
  ['roughness', 0.2],
  ['haze_far', 30],
])
  panel.set(key, value);
viewer.show(frame);
if (viewer.png() === before) throw new Error('changing the panel left the picture as it was');
panel.reset();
viewer.show(frame);
if (panel.state.camera !== 'bundle' || panel.state.shadows !== true) throw new Error('reset left the panel changed');
const shadows = document.querySelector('input[name=shadows]');
shadows.click();
if (panel.state.shadows !== false) throw new Error('the shadows switch did nothing');
shadows.click();
const play = document.querySelector('#playback .play');
play.click();
await new Promise(r => setTimeout(r, 400));
const moved = document.querySelector('input[name=frame]').value;
play.click();
if (+moved === frame) throw new Error('playing did not move the frame');
document.querySelector('input[name=ground]').click();
viewer.show(frame);
for (const [format, type] of [
  ['gif', 'image/gif'],
  ['mp4', 'video/mp4'],
]) {
  const file = await viewer.record(format, 160);
  if (file.type !== type || file.size < 1000) throw new Error(`${format}: got ${file.type}, ${file.size} bytes`);
}
if (document.querySelector('canvas').width < 400) throw new Error('recording left the stage at the video size');
