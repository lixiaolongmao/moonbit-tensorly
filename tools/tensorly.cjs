#!/usr/bin/env node
"use strict";

const fs = require("fs");
const path = require("path");
const crypto = require("crypto");

const SCHEMA = "lixiaolongmao.tensorly.v1";
const VERSION = "0.2.2";
const MAX_INPUT_BYTES = 16 * 1024 * 1024; // 16 MiB fail-closed cap

function errorJson(code, message) {
  return JSON.stringify(
    {
      schema: SCHEMA,
      ok: false,
      error_code: code,
      error: message,
    },
    null,
    2
  ) + "\n";
}

function failInput(code, message) {
  process.stderr.write(errorJson(code, message));
  process.exit(2);
}

function loadBridge() {
  const repoRoot = path.resolve(__dirname, "..");
  const candidates = [
    path.join(repoRoot, "_build", "js", "release", "build", "js", "js.js"),
    path.join(repoRoot, "_build", "js", "debug", "build", "js", "js.js"),
  ];
  for (const cand of candidates) {
    if (fs.existsSync(cand)) {
      return require(cand);
    }
  }
  failInput(
    "BRIDGE_NOT_BUILT",
    "Compiled MoonBit JS bridge not found. Run `moon build --target js --release` first."
  );
}

function readFileCapped(filePath) {
  let stat;
  try {
    stat = fs.statSync(filePath);
  } catch (err) {
    failInput("IO_ERROR", `Cannot stat input file '${filePath}': ${err.message}`);
  }
  if (!stat.isFile()) {
    failInput("IO_ERROR", `Input path is not a regular file: '${filePath}'`);
  }
  if (stat.size > MAX_INPUT_BYTES) {
    failInput(
      "SIZE_LIMIT_EXCEEDED",
      `Input file '${filePath}' (${stat.size} bytes) exceeds 16 MiB limit (${MAX_INPUT_BYTES} bytes).`
    );
  }
  let buf;
  try {
    buf = fs.readFileSync(filePath);
  } catch (err) {
    failInput("IO_ERROR", `Cannot read input file '${filePath}': ${err.message}`);
  }
  if (buf.length > MAX_INPUT_BYTES) {
    failInput(
      "SIZE_LIMIT_EXCEEDED",
      `Input file '${filePath}' (${buf.length} bytes) exceeds 16 MiB limit (${MAX_INPUT_BYTES} bytes).`
    );
  }
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function readStdinCapped() {
  const chunks = [];
  let total = 0;
  const chunkBuf = Buffer.allocUnsafe(65536);
  while (true) {
    let bytesRead = 0;
    try {
      bytesRead = fs.readSync(0, chunkBuf, 0, chunkBuf.length, null);
    } catch (err) {
      if (err.code === "EAGAIN") {
        continue;
      }
      failInput("IO_ERROR", `Failed reading stdin: ${err.message}`);
    }
    if (bytesRead === 0) {
      break;
    }
    total += bytesRead;
    if (total > MAX_INPUT_BYTES) {
      failInput(
        "SIZE_LIMIT_EXCEEDED",
        `Stdin payload exceeds 16 MiB limit (${MAX_INPUT_BYTES} bytes).`
      );
    }
    chunks.push(Buffer.from(chunkBuf.subarray(0, bytesRead)));
  }
  const combined = Buffer.concat(chunks, total);
  return new Uint8Array(combined.buffer, combined.byteOffset, combined.byteLength);
}

function writeOutputAtomic(outPath, content, exclusive) {
  const absOut = path.resolve(outPath);
  const parentDir = path.dirname(absOut);
  if (!fs.existsSync(parentDir)) {
    failInput("IO_ERROR", `Output directory does not exist: '${parentDir}'`);
  }
  const payload = Buffer.from(content, "utf8");
  if (exclusive) {
    // Atomic O_CREAT | O_EXCL write directly to destination (fails closed on collision)
    let fd;
    try {
      fd = fs.openSync(absOut, "wx", 0o644);
    } catch (err) {
      if (err.code === "EEXIST") {
        failInput("OUTPUT_EXISTS", `Refusing to overwrite existing file under --exclusive: '${absOut}'`);
      }
      failInput("IO_ERROR", `Cannot create exclusive output '${absOut}': ${err.message}`);
    }
    try {
      fs.writeFileSync(fd, payload);
      fs.fsyncSync(fd);
    } catch (err) {
      try {
        fs.closeSync(fd);
      } catch (_ignored) {}
      try {
        fs.unlinkSync(absOut);
      } catch (_ignored) {}
      failInput("IO_ERROR", `Failed writing output '${absOut}': ${err.message}`);
    }
    fs.closeSync(fd);
    return;
  }
  // Atomic temp-file + rename replacement
  const rand = crypto.randomBytes(6).toString("hex");
  const tmpPath = path.join(parentDir, `.tensorly-tmp-${process.pid}-${rand}`);
  let fd;
  try {
    fd = fs.openSync(tmpPath, "wx", 0o644);
    fs.writeFileSync(fd, payload);
    fs.fsyncSync(fd);
    fs.closeSync(fd);
    fs.renameSync(tmpPath, absOut);
  } catch (err) {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch (_ignored) {}
    }
    try {
      if (fs.existsSync(tmpPath)) {
        fs.unlinkSync(tmpPath);
      }
    } catch (_ignored) {}
    failInput("IO_ERROR", `Failed atomic write to '${absOut}': ${err.message}`);
  }
}

function parseIntOpt(name, raw) {
  if (!/^-?\d+$/.test(raw)) {
    failInput("INVALID_ARGUMENT", `Option --${name} expects an integer, got '${raw}'`);
  }
  const n = Number.parseInt(raw, 10);
  if (!Number.isSafeInteger(n)) {
    failInput("INVALID_ARGUMENT", `Option --${name} out of integer range: '${raw}'`);
  }
  return n;
}

function parseFloatOpt(name, raw) {
  const n = Number(raw);
  if (!Number.isFinite(n)) {
    failInput("INVALID_ARGUMENT", `Option --${name} expects a finite number, got '${raw}'`);
  }
  return n;
}

function printHelp() {
  const txt = [
    `moonbit-tensorly CLI v${VERSION} (schema: ${SCHEMA})`,
    "",
    "Usage:",
    "  node tools/tensorly.cjs <command> [file | --stdin] [options]",
    "",
    "Commands:",
    "  info         Tensor metadata, norms, and mode singular-value spectra",
    "  unfold       Mode-n C-order matricization (--mode <m>)",
    "  cp           CP / PARAFAC ALS decomposition (--rank <r> --init svd|det --seed <s> --max-iter <n> --tol <e>)",
    "  ncp          Non-Negative CP (HALS) decomposition (--rank <r> --init svd|det --seed <s> --max-iter <n> --tol <e>)",
    "  tucker       Tucker HOSVD / HOOI decomposition (--ranks <r0,r1,...> [--hosvd|--hooi] --max-iter <n> --tol <e>)",
    "  ntucker      Non-Negative Tucker decomposition (--ranks <r0,r1,...> --init svd|det --seed <s> --max-iter <n> --tol <e>)",
    "  complete     Masked CP-ALS tensor completion (<file> --mask <mask_file> --rank <r> --init svd|det --max-iter <n> --tol <e>)",
    "  tt           Tensor-Train TT-SVD decomposition ([--ranks <1,r1,...,1>] [--tol <e>])",
    "  tt-round     Tensor-Train Oseledets TT-Rounding ([--ranks <1,r1,...,1>] [--tol <e>])",
    "  audit        Fail-closed independent audit gate (--method cp|ncp|tucker|ntucker|tt|all --rank <r> --ranks <...> --max-error <e>)",
    "  diff         Compare two tensors in canonical physical C-order space (<fileA> <fileB> [--tol <e>])",
    "  render-svg   Render offline 3-panel SVG diagnostics ([--rank <r>] [--out <path>] [--exclusive])",
    "  render-html  Render offline HTML5 audit dashboard ([--rank <r>] [--out <path>] [--exclusive])",
    "",
    "Global Options:",
    "  --stdin      Read raw tensor bytes from standard input (16 MiB cap)",
    "  --out <path> Atomically write output to <path>",
    "  --exclusive  Fail closed (exit 2) if --out target already exists",
    "  --version    Print CLI version and schema",
    "  --help, -h   Show this help message",
    "",
    "Exit Codes:",
    "  0  Success / Audit certified / Diff within tolerance",
    "  2  CLI argument, I/O, size-limit, encoding, parse, or --exclusive collision error",
    "  3  Audit gate failed (certified=false) or diff threshold exceeded",
    "",
  ].join("\n");
  process.stdout.write(txt);
}

function dispatchEnvelope(envelope, outPath, exclusive) {
  const nl = envelope.indexOf("\n");
  if (nl < 0) {
    failInput("INTERNAL_ERROR", "Malformed bridge response envelope");
  }
  const code = Number.parseInt(envelope.slice(0, nl), 10);
  const body = envelope.slice(nl + 1);
  if (code === 2) {
    process.stderr.write(body);
    process.exit(2);
  }
  if (outPath !== null) {
    writeOutputAtomic(outPath, body, exclusive);
  } else {
    process.stdout.write(body);
  }
  process.exit(code);
}

function main() {
  const argv = process.argv.slice(2);
  if (argv.length === 0 || argv[0] === "--help" || argv[0] === "-h") {
    printHelp();
    process.exit(0);
  }
  if (argv[0] === "--version") {
    process.stdout.write(
      JSON.stringify({ schema: SCHEMA, version: VERSION, max_input_bytes: MAX_INPUT_BYTES }) + "\n"
    );
    process.exit(0);
  }

  const cmd = argv[0];
  const validCommands = new Set([
    "info",
    "unfold",
    "cp",
    "ncp",
    "tucker",
    "ntucker",
    "complete",
    "tt",
    "tt-round",
    "audit",
    "diff",
    "render-svg",
    "render-html",
  ]);
  if (!validCommands.has(cmd)) {
    failInput("UNKNOWN_COMMAND", `Unknown command '${cmd}'. Run with --help for usage.`);
  }

  const positional = [];
  let useStdin = false;
  let outPath = null;
  let exclusive = false;
  let mode = 0;
  let rank = 3;
  let ranksCsv = "";
  let initMode = "svd";
  let seed = 42;
  let maxIter = 250;
  let tol = cmd === "tt" || cmd === "tt-round" ? 0.0 : cmd === "diff" ? 1e-12 : 1e-10;
  let useHooi = true;
  let method = "all";
  let maxError = 1e-4;
  let maskPath = null;

  for (let i = 1; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--stdin") {
      useStdin = true;
    } else if (arg === "--exclusive") {
      exclusive = true;
    } else if (arg === "--hosvd") {
      useHooi = false;
    } else if (arg === "--hooi") {
      useHooi = true;
    } else if (arg === "--out") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --out");
      outPath = argv[++i];
    } else if (arg === "--mode") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --mode");
      mode = parseIntOpt("mode", argv[++i]);
    } else if (arg === "--rank") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --rank");
      rank = parseIntOpt("rank", argv[++i]);
    } else if (arg === "--ranks") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --ranks");
      ranksCsv = argv[++i];
    } else if (arg === "--init") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --init");
      initMode = argv[++i].toLowerCase();
      if (initMode !== "svd" && initMode !== "det") {
        failInput("INVALID_ARGUMENT", `--init must be 'svd' or 'det', got '${initMode}'`);
      }
    } else if (arg === "--seed") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --seed");
      seed = parseIntOpt("seed", argv[++i]);
    } else if (arg === "--max-iter") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --max-iter");
      maxIter = parseIntOpt("max-iter", argv[++i]);
    } else if (arg === "--tol") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --tol");
      tol = parseFloatOpt("tol", argv[++i]);
    } else if (arg === "--method") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --method");
      method = argv[++i].toLowerCase();
    } else if (arg === "--max-error") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --max-error");
      maxError = parseFloatOpt("max-error", argv[++i]);
    } else if (arg === "--mask") {
      if (i + 1 >= argv.length) failInput("INVALID_ARGUMENT", "Missing value for --mask");
      maskPath = argv[++i];
    } else if (arg === "--help" || arg === "-h") {
      printHelp();
      process.exit(0);
    } else if (arg.startsWith("-")) {
      failInput("INVALID_ARGUMENT", `Unknown option '${arg}'`);
    } else {
      positional.push(arg);
    }
  }

  if (exclusive && outPath === null) {
    failInput("INVALID_ARGUMENT", "--exclusive requires --out <path>");
  }

  const bridge = loadBridge();

  if (cmd === "diff") {
    if (useStdin || positional.length !== 2) {
      failInput("INVALID_ARGUMENT", "diff requires exactly two input file paths: diff <fileA> <fileB>");
    }
    const rawA = readFileCapped(positional[0]);
    const rawB = readFileCapped(positional[1]);
    dispatchEnvelope(bridge.cli_diff(rawA, rawB, tol), outPath, exclusive);
    return;
  }

  if (cmd === "complete") {
    if (maskPath === null) {
      failInput("INVALID_ARGUMENT", "Command 'complete' requires --mask <mask_file>");
    }
    if (useStdin && positional.length > 0) {
      failInput("INVALID_ARGUMENT", "Specify either an input file path OR --stdin, not both");
    }
    if (!useStdin && positional.length !== 1) {
      failInput("INVALID_ARGUMENT", "Command 'complete' requires one input file path or --stdin");
    }
    const rawTensor = useStdin ? readStdinCapped() : readFileCapped(positional[0]);
    const rawMask = readFileCapped(maskPath);
    dispatchEnvelope(
      bridge.cli_complete(rawTensor, rawMask, rank, initMode === "svd", seed, maxIter, tol),
      outPath,
      exclusive
    );
    return;
  }

  if (useStdin && positional.length > 0) {
    failInput("INVALID_ARGUMENT", "Specify either an input file path OR --stdin, not both");
  }
  if (!useStdin && positional.length !== 1) {
    failInput("INVALID_ARGUMENT", `Command '${cmd}' requires one input file path or --stdin`);
  }

  const rawBytes = useStdin ? readStdinCapped() : readFileCapped(positional[0]);
  const useSvdInit = initMode === "svd";

  let env;
  if (cmd === "info") {
    env = bridge.cli_info(rawBytes);
  } else if (cmd === "unfold") {
    env = bridge.cli_unfold(rawBytes, mode);
  } else if (cmd === "cp") {
    env = bridge.cli_cp(rawBytes, rank, useSvdInit, seed, maxIter, tol);
  } else if (cmd === "ncp") {
    env = bridge.cli_ncp(rawBytes, rank, useSvdInit, seed, maxIter, tol);
  } else if (cmd === "tucker") {
    env = bridge.cli_tucker(rawBytes, ranksCsv, useHooi, maxIter, tol);
  } else if (cmd === "ntucker") {
    env = bridge.cli_ntucker(rawBytes, ranksCsv, useSvdInit, seed, maxIter, tol);
  } else if (cmd === "tt") {
    env = bridge.cli_tt(rawBytes, ranksCsv, tol);
  } else if (cmd === "tt-round") {
    env = bridge.cli_tt_round(rawBytes, ranksCsv, tol);
  } else if (cmd === "audit") {
    env = bridge.cli_audit(rawBytes, method, rank, ranksCsv, maxError);
  } else if (cmd === "render-svg") {
    env = bridge.cli_render_svg(rawBytes, rank);
  } else if (cmd === "render-html") {
    env = bridge.cli_render_html(rawBytes, rank);
  } else {
    failInput("UNKNOWN_COMMAND", `Unhandled command '${cmd}'`);
  }

  dispatchEnvelope(env, outPath, exclusive);
}

main();
