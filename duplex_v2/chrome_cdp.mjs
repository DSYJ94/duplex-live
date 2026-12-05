import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { accessSync, constants } from 'node:fs';
import { lstat, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export function resolveChromeExecutable(env = process.env, check = accessSync) {
  if (env.DUPLEX_CHROME) return env.DUPLEX_CHROME;
  const candidates = [
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ];
  for (const path of candidates) {
    try {
      check(path, constants.X_OK);
      return path;
    } catch {}
  }
  return candidates[0];
}

export async function startMutedChrome({ signedInProfile } = {}) {
  if (signedInProfile) {
    const info = await lstat(signedInProfile);
    if (!info.isDirectory() || (info.mode & 0o077) || info.uid !== process.getuid()) {
      throw new Error('Use a private, dedicated Chrome replay profile owned by the current user');
    }
  }
  const profile = signedInProfile ?? await mkdtemp(join(tmpdir(), 'duplex-chrome-'));
  const executable = resolveChromeExecutable();
  const chrome = spawn(executable, ['--headless', '--mute-audio', '--disable-audio-output', '--no-first-run', '--disable-background-networking',
    '--remote-debugging-pipe', '--user-data-dir=' + profile, 'about:blank'],
  { stdio: ['ignore', 'ignore', 'inherit', 'pipe', 'pipe'] });

  const pending = new Map();
  let requestId = 0;
  let receiveBuffer = '';
  let chromeError;
  function disconnected(error) {
    chromeError = error;
    for (const { reject } of pending.values()) reject(error);
  }
  chrome.once('error', disconnected);
  chrome.once('exit', (code, signal) => disconnected(new Error('Chrome exited: ' + (signal || code))));
  chrome.stdio[3].on('error', disconnected);
  chrome.stdio[4].setEncoding('utf8').on('data', data => {
    receiveBuffer += data;
    let end;
    while ((end = receiveBuffer.indexOf('\0')) >= 0) {
      const message = JSON.parse(receiveBuffer.slice(0, end));
      receiveBuffer = receiveBuffer.slice(end + 1);
      const item = pending.get(message.id);
      if (item) {
        if (message.error) item.reject(new Error(message.error.message));
        else item.resolve(message.result);
      }
    }
  });

  async function cdp(method, params = {}, sessionId) {
    if (chromeError) throw chromeError;
    const id = ++requestId;
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        timer = setTimeout(() => reject(new Error('Chrome command timed out: ' + method)), 35_000);
        chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0');
      });
    } finally {
      clearTimeout(timer);
      pending.delete(id);
    }
  }

  async function close() {
    try {
      await cdp('Browser.close');
    } catch {
      chrome.kill();
    }
    if (chrome.exitCode === null && chrome.signalCode === null) await once(chrome, 'exit').catch(() => {});
    if (!signedInProfile) await rm(profile, { recursive: true, force: true });
  }

  try {
    const version = await cdp('Browser.getVersion');
    const { targetId } = await cdp('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp('Target.attachToTarget', { targetId, flatten: true });
    const call = (method, params) => cdp(method, params, sessionId);
    const evaluate = async (expression) => {
      const { result, exceptionDetails } = await call('Runtime.evaluate', {
        expression, awaitPromise: true, returnByValue: true, userGesture: true,
      });
      if (exceptionDetails) throw new Error(result.description || exceptionDetails.text);
      return result.value;
    };
    const page = (fn, ...args) => evaluate('(' + fn + ')(...'+ JSON.stringify(args) + ')');
    return { version: version.product, call, page, close };
  } catch (error) {
    await close();
    throw error;
  }
}
