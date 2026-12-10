import { api } from './endpoints';
import type { ParamValues, PhaseSeries, PredictResponse, TransmissionZeros, WarmupResponse } from './types';

export type SocketStatus = 'connected' | 'connecting' | 'disconnected';

export class WsTransportError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WsTransportError';
  }
}

interface WsModelMeta {
  n_freq: number;
  inference_ms: number;
  max_sigma_max: number;
  is_passive: boolean;
  s21_f0_db: number;
  f0_ghz: number;
  transmission_zeros: TransmissionZeros;
  phase_breaks: {
    s11: number[];
    s21: number[];
    s22: number[];
  };
  model_id: string;
  model_display_name: string;
  model_arch: string;
  cached?: boolean;
}

interface WsPredictHeader {
  type: 'predict_ok';
  req_id: number;
  primary: WsModelMeta;
  compare: WsModelMeta | null;
}

type WsJsonMessage =
  | { type: 'warmup_ok'; req_id: number; model_id: string; already_loaded: boolean; warmup_ms: number }
  | { type: 'prefetch_ok'; req_id: number; param_name: string; total_points: number; computed: number }
  | { type: 'error'; req_id: number | null; detail?: string };

interface PendingPredict {
  kind: 'predict';
  fGhz: number[];
  resolve: (res: { primary: PredictResponse; compare: PredictResponse | null }) => void;
  reject: (err: Error) => void;
  timer: number;
}

interface PendingWarmup {
  kind: 'warmup';
  resolve: (res: WarmupResponse) => void;
  reject: (err: Error) => void;
  timer: number;
}

type PendingRequest = PendingPredict | PendingWarmup;

function buildPhaseSeries(deg: Float32Array, breaks: readonly number[]): PhaseSeries {
  const out: PhaseSeries = new Array<number | null>(deg.length);
  for (let i = 0; i < deg.length; i++) {
    out[i] = deg[i] ?? null;
  }
  for (const idx of breaks) {
    if (idx >= 0 && idx < out.length) {
      out[idx] = null;
    }
  }
  return out;
}

function decodeModelCurves(
  buf: ArrayBuffer,
  byteOffset: number,
  meta: WsModelMeta,
  fGhz: number[],
): { response: PredictResponse; byteLength: number } {
  const n = meta.n_freq;
  const stride = n * 4;
  const s11Db = new Float32Array(buf, byteOffset, n);
  const s21Db = new Float32Array(buf, byteOffset + stride, n);
  const s22Db = new Float32Array(buf, byteOffset + 2 * stride, n);
  const s11Deg = new Float32Array(buf, byteOffset + 3 * stride, n);
  const s21Deg = new Float32Array(buf, byteOffset + 4 * stride, n);
  const s22Deg = new Float32Array(buf, byteOffset + 5 * stride, n);

  return {
    byteLength: 6 * stride,
    response: {
      f_ghz: fGhz,
      s11_db: s11Db,
      s21_db: s21Db,
      s22_db: s22Db,
      s11_phase_deg: buildPhaseSeries(s11Deg, meta.phase_breaks.s11),
      s21_phase_deg: buildPhaseSeries(s21Deg, meta.phase_breaks.s21),
      s22_phase_deg: buildPhaseSeries(s22Deg, meta.phase_breaks.s22),
      inference_ms: meta.inference_ms,
      max_sigma_max: meta.max_sigma_max,
      is_passive: meta.is_passive,
      s21_f0_db: meta.s21_f0_db,
      f0_ghz: meta.f0_ghz,
      transmission_zeros: meta.transmission_zeros,
      model_id: meta.model_id,
      model_display_name: meta.model_display_name,
      model_arch: meta.model_arch,
      cached: meta.cached,
    },
  };
}

class PredictSocketClient {
  private ws: WebSocket | null = null;
  private status: SocketStatus = 'disconnected';
  private statusListeners = new Set<(status: SocketStatus) => void>();
  private pending = new Map<number, PendingRequest>();
  private nextReqId = 1;
  private reconnectTimer: number | null = null;
  private backoffMs = 500;
  private decoder = new TextDecoder();

  getStatus(): SocketStatus {
    return this.status;
  }

  get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  subscribeStatus(listener: (status: SocketStatus) => void): () => void {
    this.statusListeners.add(listener);
    return () => {
      this.statusListeners.delete(listener);
    };
  }

  private setStatus(next: SocketStatus) {
    if (this.status === next) return;
    this.status = next;
    for (const listener of this.statusListeners) {
      listener(next);
    }
  }

  connect(): void {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/ws/predict`;
    this.setStatus('connecting');

    try {
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;

      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.backoffMs = 500;
        this.setStatus('connected');
      };

      ws.onmessage = (ev: MessageEvent) => {
        if (ev.data instanceof ArrayBuffer) {
          this.handleBinaryFrame(ev.data);
        } else if (typeof ev.data === 'string') {
          this.handleTextFrame(ev.data);
        }
      };

      ws.onerror = () => {
        // onclose will handle cleanup and reconnect
      };

      ws.onclose = () => {
        if (this.ws === ws) {
          this.ws = null;
        }
        this.setStatus('disconnected');
        this.rejectAllPending(new WsTransportError('WebSocket disconnected'));
        this.scheduleReconnect();
      };
    } catch {
      this.setStatus('disconnected');
      this.scheduleReconnect();
    }
  }

  private scheduleReconnect() {
    if (this.reconnectTimer !== null) return;
    const delay = this.backoffMs;
    this.backoffMs = Math.min(5000, this.backoffMs * 2);
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  private rejectAllPending(err: Error) {
    for (const [id, entry] of this.pending) {
      window.clearTimeout(entry.timer);
      entry.reject(err);
      this.pending.delete(id);
    }
  }

  private handleTextFrame(raw: string) {
    let msg: WsJsonMessage;
    try {
      msg = JSON.parse(raw) as WsJsonMessage;
    } catch {
      return;
    }
    if (msg.type === 'prefetch_ok') return;
    if (msg.req_id === null || msg.req_id === undefined) return;
    const entry = this.pending.get(msg.req_id);
    if (!entry) return;
    this.pending.delete(msg.req_id);
    window.clearTimeout(entry.timer);

    if (msg.type === 'error') {
      entry.reject(new Error(msg.detail || 'Ошибка расчёта по WebSocket'));
      return;
    }

    if (msg.type === 'warmup_ok' && entry.kind === 'warmup') {
      entry.resolve({
        status: 'ok',
        model_id: msg.model_id,
        already_loaded: msg.already_loaded,
        warmup_ms: msg.warmup_ms,
      });
    }
  }

  private handleBinaryFrame(buf: ArrayBuffer) {
    if (buf.byteLength < 4) return;
    const view = new DataView(buf);
    const headerLen = view.getUint32(0, true);
    if (4 + headerLen > buf.byteLength) return;

    const headerJson = this.decoder.decode(new Uint8Array(buf, 4, headerLen));
    const header = JSON.parse(headerJson) as WsPredictHeader;

    const entry = this.pending.get(header.req_id);
    if (!entry || entry.kind !== 'predict') return;
    this.pending.delete(header.req_id);
    window.clearTimeout(entry.timer);

    try {
      let offset = 4 + headerLen;
      const primaryDecoded = decodeModelCurves(buf, offset, header.primary, entry.fGhz);
      offset += primaryDecoded.byteLength;

      let compareResponse: PredictResponse | null = null;
      if (header.compare) {
        const cmpDecoded = decodeModelCurves(buf, offset, header.compare, entry.fGhz);
        compareResponse = cmpDecoded.response;
      }

      entry.resolve({
        primary: primaryDecoded.response,
        compare: compareResponse,
      });
    } catch (err) {
      entry.reject(err instanceof Error ? err : new WsTransportError(String(err)));
    }
  }

  predict(
    req: {
      filterId?: string | null;
      modelId: string | null;
      compareModelId: string;
      params: ParamValues;
      checkBounds?: boolean;
    },
    fGhz: number[],
  ): Promise<{ primary: PredictResponse; compare: PredictResponse | null }> {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new WsTransportError('WebSocket is not open'));
    }

    const reqId = this.nextReqId++;
    return new Promise((resolve, reject) => {
      const timer = window.setTimeout(() => {
        if (this.pending.delete(reqId)) {
          reject(new WsTransportError('WebSocket predict timeout'));
        }
      }, 15_000);

      this.pending.set(reqId, { kind: 'predict', fGhz, resolve, reject, timer });

      try {
        ws.send(
          JSON.stringify({
            type: 'predict',
            req_id: reqId,
            filter_id: req.filterId ?? null,
            model_id: req.modelId,
            compare_model_id: req.compareModelId,
            params: req.params,
            check_bounds: req.checkBounds ?? true,
          }),
        );
      } catch (err) {
        window.clearTimeout(timer);
        this.pending.delete(reqId);
        reject(new WsTransportError(err instanceof Error ? err.message : String(err)));
      }
    });
  }

  async warmup(modelId: string, filterId?: string | null): Promise<WarmupResponse> {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return api.warmupModel(modelId, filterId);
    }

    const reqId = this.nextReqId++;
    try {
      return await new Promise<WarmupResponse>((resolve, reject) => {
        const timer = window.setTimeout(() => {
          if (this.pending.delete(reqId)) {
            reject(new WsTransportError('WebSocket warmup timeout'));
          }
        }, 20_000);

        this.pending.set(reqId, { kind: 'warmup', resolve, reject, timer });
        ws.send(
          JSON.stringify({
            type: 'warmup',
            req_id: reqId,
            filter_id: filterId ?? null,
            model_id: modelId,
          }),
        );
      });
    } catch (err) {
      if (err instanceof WsTransportError) {
        return api.warmupModel(modelId, filterId);
      }
      throw err;
    }
  }

  prefetchSweep(req: {
    filterId?: string | null;
    modelId: string | null;
    compareModelId: string;
    params: ParamValues;
    paramName: string;
    stepMm: number;
    radiusSteps?: number;
    checkBounds?: boolean;
  }): boolean {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }

    const reqId = this.nextReqId++;
    try {
      ws.send(
        JSON.stringify({
          type: 'prefetch_sweep',
          req_id: reqId,
          filter_id: req.filterId ?? null,
          model_id: req.modelId,
          compare_model_id: req.compareModelId,
          params: req.params,
          param_name: req.paramName,
          step_mm: req.stepMm,
          radius_steps: req.radiusSteps ?? null,
          check_bounds: req.checkBounds ?? true,
        }),
      );
      return true;
    } catch {
      return false;
    }
  }
}

export const predictSocket = new PredictSocketClient();
