"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";

type VehicleClass = "car" | "truck" | "bus" | "motorcycle";

type DetectionEvent = {
  id: string;
  timestamp: string;
  location: string;
  plateNumber: string;
  confidence: number;
  fineAmount: number;
  status: "Pending" | "Issued" | "Dismissed";
  vehicleType: VehicleClass;
  evidence: string;
};

const VEHICLE_CLASSES: VehicleClass[] = ["car", "truck", "bus", "motorcycle"];
const STORAGE_KEY = "agentic-parking-events";

export default function HomePage() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const isProcessingRef = useRef(false);

  const [model, setModel] = useState<import("@tensorflow-models/coco-ssd").ObjectDetection | null>(null);
  const [detectionActive, setDetectionActive] = useState(true);
  const [loadingError, setLoadingError] = useState<string | null>(null);
  const [location, setLocation] = useState("Sector 17 Market - No Parking Lane");
  const [fineAmount, setFineAmount] = useState(500);
  const [events, setEvents] = useState<DetectionEvent[]>([]);
  const [isCameraReady, setIsCameraReady] = useState(false);
  const [lastNotice, setLastNotice] = useState<DetectionEvent | null>(null);

  useEffect(() => {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) {
      try {
        const parsed: DetectionEvent[] = JSON.parse(stored);
        setEvents(parsed);
      } catch (error) {
        console.warn("Failed to parse stored events", error);
      }
    }
  }, []);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(events));
  }, [events]);

  useEffect(() => {
    let cancelled = false;

    const init = async () => {
      try {
        const [{ default: cocoSsd }, tf] = await Promise.all([
          import("@tensorflow-models/coco-ssd"),
          import("@tensorflow/tfjs")
        ]);

        if (cancelled) return;

        await tf.ready();
        if (tf.getBackend() !== "webgl") {
          try {
            await tf.setBackend("webgl");
          } catch (error) {
            console.warn("Falling back to", tf.getBackend(), error);
          }
        }
        setModel(await cocoSsd.load({ base: "lite_mobilenet_v2" }));
      } catch (error) {
        console.error(error);
        setLoadingError("Failed to load detection models.");
      }
    };

    init();

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const setupCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setIsCameraReady(true);
        }
      } catch (error) {
        console.error("Camera access denied or unavailable", error);
        setLoadingError("Unable to access camera. Please ensure permissions are granted.");
      }
    };

    setupCamera();

    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const drawDetections = useCallback((predictions: import("@tensorflow-models/coco-ssd").DetectedObject[]) => {
    const canvas = overlayRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { videoWidth, videoHeight } = video;
    canvas.width = videoWidth;
    canvas.height = videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 3;
    ctx.font = "18px 'Segoe UI', sans-serif";

    predictions.forEach((prediction) => {
      const [x, y, width, height] = prediction.bbox;
      ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
      ctx.fillStyle = "rgba(56, 189, 248, 0.2)";
      ctx.fillRect(x, y, width, height);
      ctx.strokeRect(x, y, width, height);

      const label = `${prediction.class} ${(prediction.score * 100).toFixed(1)}%`;
      const textWidth = ctx.measureText(label).width + 12;
      const textHeight = 22;
      ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
      ctx.fillRect(x, y - textHeight, textWidth, textHeight);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(label, x + 6, y - 6);
    });
  }, []);

  const processDetection = useCallback(
    async (prediction: import("@tensorflow-models/coco-ssd").DetectedObject) => {
      const video = videoRef.current;
      if (!video) return;

      const [x, y, width, height] = prediction.bbox;
      const snapCanvas = document.createElement("canvas");
      const evidenceCanvas = document.createElement("canvas");
      const normalizedX = Math.max(0, x);
      const normalizedY = Math.max(0, y);
      const normalizedWidth = Math.min(video.videoWidth - normalizedX, width);
      const normalizedHeight = Math.min(video.videoHeight - normalizedY, height);

      snapCanvas.width = Math.max(1, normalizedWidth);
      snapCanvas.height = Math.max(1, normalizedHeight);
      evidenceCanvas.width = video.videoWidth;
      evidenceCanvas.height = video.videoHeight;

      const snapCtx = snapCanvas.getContext("2d");
      const evidenceCtx = evidenceCanvas.getContext("2d");
      if (!snapCtx || !evidenceCtx) return;

      evidenceCtx.drawImage(video, 0, 0, evidenceCanvas.width, evidenceCanvas.height);
      snapCtx.drawImage(
        video,
        normalizedX,
        normalizedY,
        normalizedWidth,
        normalizedHeight,
        0,
        0,
        snapCanvas.width,
        snapCanvas.height
      );

      const evidenceDataUrl = evidenceCanvas.toDataURL("image/jpeg", 0.85);

      try {
        const { recognize } = await import("tesseract.js");
        const { data } = await recognize(
          snapCanvas,
          "eng",
          {
            tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
          } as Record<string, unknown>
        );
        const cleaned = data.text.replace(/[^A-Za-z0-9]/g, "").toUpperCase();
        const plateNumber = cleaned.slice(0, 10) || `UNKNOWN-${Date.now().toString().slice(-4)}`;

        const detectionEvent: DetectionEvent = {
          id: uuidv4(),
          timestamp: new Date().toISOString(),
          location,
          plateNumber,
          confidence: prediction.score,
          fineAmount,
          status: "Pending",
          vehicleType: prediction.class as VehicleClass,
          evidence: evidenceDataUrl,
        };

        setEvents((prev) => [detectionEvent, ...prev]);
        setLastNotice(detectionEvent);
      } catch (error) {
        console.error("OCR error", error);
      }
    },
    [fineAmount, location]
  );

  useEffect(() => {
    if (!model || !detectionActive) return;

    let animationFrameId: number;

    const detectFrame = async () => {
      if (!videoRef.current || !model || !isCameraReady || isProcessingRef.current) {
        animationFrameId = requestAnimationFrame(detectFrame);
        return;
      }

      try {
        const predictions = await model.detect(videoRef.current);
        const vehiclePredictions = predictions
          .filter(
            (prediction) =>
              VEHICLE_CLASSES.includes(prediction.class as VehicleClass) && prediction.score > 0.6
          )
          .sort((a, b) => b.score - a.score);

        drawDetections(vehiclePredictions);

        if (vehiclePredictions.length > 0) {
          isProcessingRef.current = true;
          await processDetection(vehiclePredictions[0]);
          setTimeout(() => {
            isProcessingRef.current = false;
          }, 2500);
        }
      } catch (error) {
        console.error("Detection loop error", error);
        setLoadingError("Realtime detection encountered an error.");
      } finally {
        animationFrameId = requestAnimationFrame(detectFrame);
      }
    };

    animationFrameId = requestAnimationFrame(detectFrame);

    return () => {
      cancelAnimationFrame(animationFrameId);
    };
  }, [model, detectionActive, drawDetections, processDetection, isCameraReady]);

  const updateStatus = useCallback((id: string, status: DetectionEvent["status"]) => {
    setEvents((prev) => prev.map((event) => (event.id === id ? { ...event, status } : event)));
  }, []);

  const clearEvents = useCallback(() => {
    if (confirm("Clear all violation records?")) {
      setEvents([]);
      setLastNotice(null);
    }
  }, []);

  const totalOutstanding = useMemo(
    () =>
      events.reduce(
        (acc, event) => (event.status === "Pending" ? acc + event.fineAmount : acc),
        0
      ),
    [events]
  );

  return (
    <main>
      <header style={{ display: "flex", flexDirection: "column", gap: "1rem", marginBottom: "2.5rem" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "1rem" }}>
          <div style={{ flex: 1, minWidth: "260px" }}>
            <h1 style={{ fontSize: "2.5rem", marginBottom: "0.5rem" }}>Autonomous Parking Enforcement</h1>
            <p style={{ color: "var(--muted)", maxWidth: "640px" }}>
              Always-on CCTV powered detection for no-parking zones. Vehicles are identified in realtime,
              license plates are OCR scanned, and fines are queued for issuance automatically.
            </p>
          </div>
          <section
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "0.5rem",
              padding: "1rem 1.5rem",
              background: "rgba(30, 41, 59, 0.85)",
              borderRadius: "1rem",
              minWidth: "220px",
              boxShadow: "0 18px 40px rgba(15, 23, 42, 0.25)",
            }}
          >
            <span style={{ fontSize: "0.75rem", letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--muted)" }}>
              Outstanding fines
            </span>
            <strong style={{ fontSize: "1.75rem" }}>₹{totalOutstanding.toLocaleString()}</strong>
            <span style={{ color: "var(--muted)", fontSize: "0.9rem" }}>{events.filter((event) => event.status === "Pending").length} pending cases</span>
          </section>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem" }}>
          <label style={{ display: "flex", flexDirection: "column", gap: "0.4rem", minWidth: "260px", flex: 1 }}>
            <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Monitoring zone</span>
            <input
              value={location}
              onChange={(event) => setLocation(event.target.value)}
              placeholder="Describe the restricted zone"
              style={{
                padding: "0.85rem 1rem",
                background: "rgba(15, 23, 42, 0.9)",
                border: "1px solid rgba(148, 163, 184, 0.25)",
                borderRadius: "0.75rem",
                color: "var(--text)",
              }}
            />
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: "0.4rem", width: "180px" }}>
            <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Fine amount (₹)</span>
            <input
              type="number"
              min={0}
              step={50}
              value={fineAmount}
              onChange={(event) => setFineAmount(Number(event.target.value))}
              style={{
                padding: "0.85rem 1rem",
                background: "rgba(15, 23, 42, 0.9)",
                border: "1px solid rgba(148, 163, 184, 0.25)",
                borderRadius: "0.75rem",
                color: "var(--text)",
              }}
            />
          </label>
          <button
            onClick={() => setDetectionActive((prev) => !prev)}
            style={{
              padding: "0.85rem 1.5rem",
              borderRadius: "0.75rem",
              border: "none",
              background: detectionActive ? "var(--accent)" : "rgba(148, 163, 184, 0.3)",
              color: detectionActive ? "#0f172a" : "var(--text)",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {detectionActive ? "Pause detection" : "Resume detection"}
          </button>
          <button
            onClick={clearEvents}
            style={{
              padding: "0.85rem 1.5rem",
              borderRadius: "0.75rem",
              border: "1px solid rgba(148, 163, 184, 0.4)",
              background: "transparent",
              color: "var(--muted)",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            Clear records
          </button>
        </div>
      </header>

      {loadingError && (
        <div
          style={{
            marginBottom: "1.5rem",
            padding: "1rem 1.5rem",
            borderRadius: "0.75rem",
            background: "rgba(248, 113, 113, 0.12)",
            border: "1px solid rgba(248, 113, 113, 0.45)",
          }}
        >
          <strong style={{ display: "block", marginBottom: "0.5rem" }}>System notice</strong>
          <span>{loadingError}</span>
        </div>
      )}

      <section style={{ display: "grid", gap: "2rem", gridTemplateColumns: "minmax(0, 1.1fr) minmax(0, 0.9fr)", alignItems: "start" }}>
        <div
          style={{
            position: "relative",
            background: "rgba(15, 23, 42, 0.85)",
            borderRadius: "1.5rem",
            overflow: "hidden",
            minHeight: "420px",
            boxShadow: "0 30px 60px rgba(2, 6, 23, 0.4)",
          }}
        >
          <video
            ref={videoRef}
            muted
            playsInline
            style={{ width: "100%", height: "100%", objectFit: "cover", filter: detectionActive ? "none" : "grayscale(80%)" }}
          />
          <canvas
            ref={overlayRef}
            style={{
              position: "absolute",
              top: 0,
              left: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
            }}
          />
          {!isCameraReady && (
            <div
              style={{
                position: "absolute",
                inset: 0,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                backdropFilter: "blur(6px)",
                background: "rgba(15, 23, 42, 0.75)",
              }}
            >
              <span style={{ color: "var(--muted)", fontSize: "1rem" }}>Initialising CCTV feed…</span>
            </div>
          )}
        </div>

        <aside
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "1.5rem",
            background: "rgba(30, 41, 59, 0.8)",
            borderRadius: "1.5rem",
            padding: "1.75rem",
            boxShadow: "0 22px 40px rgba(15, 23, 42, 0.35)",
          }}
        >
          <div>
            <h2 style={{ margin: 0, fontSize: "1.5rem" }}>Violation queue</h2>
            <p style={{ color: "var(--muted)", marginTop: "0.25rem" }}>
              Latest non-parking detections with auto-generated fine tickets.
            </p>
          </div>

          {events.length === 0 ? (
            <div style={{
              padding: "1.5rem",
              borderRadius: "1rem",
              background: "rgba(15, 23, 42, 0.6)",
              color: "var(--muted)",
              textAlign: "center",
            }}>
              Awaiting first detection… keep the camera pointed at the restricted zone.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxHeight: "520px", overflowY: "auto" }}>
              {events.map((event) => (
                <article
                  key={event.id}
                  style={{
                    display: "grid",
                    gap: "0.75rem",
                    gridTemplateColumns: "120px 1fr",
                    padding: "1rem",
                    borderRadius: "1rem",
                    background: "rgba(15, 23, 42, 0.75)",
                    border: event.status === "Pending" ? "1px solid rgba(56, 189, 248, 0.35)" : "1px solid rgba(148, 163, 184, 0.2)",
                  }}
                >
                  <img
                    src={event.evidence}
                    alt={`Evidence frame for ${event.plateNumber}`}
                    style={{
                      width: "100%",
                      height: "100px",
                      objectFit: "cover",
                      borderRadius: "0.75rem",
                      border: "1px solid rgba(148, 163, 184, 0.15)",
                    }}
                  />
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                    <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
                      <strong style={{ fontSize: "1.1rem" }}>{event.plateNumber}</strong>
                      <span
                        style={{
                          padding: "0.35rem 0.65rem",
                          borderRadius: "999px",
                          fontSize: "0.75rem",
                          textTransform: "uppercase",
                          letterSpacing: "0.08em",
                          background: "rgba(56, 189, 248, 0.15)",
                          color: "var(--accent)",
                        }}
                      >
                        {event.vehicleType}
                      </span>
                    </div>
                    <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", fontSize: "0.85rem", color: "var(--muted)" }}>
                      <span>Detected at {new Date(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
                      <span>{event.location}</span>
                      <span>Confidence {(event.confidence * 100).toFixed(0)}%</span>
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontWeight: 600 }}>Fine ₹{event.fineAmount.toLocaleString()}</span>
                      <div style={{ display: "flex", gap: "0.5rem" }}>
                        <button
                          onClick={() => updateStatus(event.id, "Issued")}
                          style={{
                            padding: "0.45rem 0.9rem",
                            borderRadius: "0.65rem",
                            border: "none",
                            background: event.status === "Issued" ? "rgba(34, 197, 94, 0.25)" : "rgba(34, 197, 94, 0.12)",
                            color: "#bbf7d0",
                            cursor: "pointer",
                            fontWeight: 600,
                          }}
                        >
                          Mark issued
                        </button>
                        <button
                          onClick={() => updateStatus(event.id, "Dismissed")}
                          style={{
                            padding: "0.45rem 0.9rem",
                            borderRadius: "0.65rem",
                            border: "none",
                            background: event.status === "Dismissed" ? "rgba(248, 113, 113, 0.3)" : "rgba(248, 113, 113, 0.15)",
                            color: "#fecaca",
                            cursor: "pointer",
                            fontWeight: 600,
                          }}
                        >
                          Dismiss
                        </button>
                        <button
                          onClick={() => updateStatus(event.id, "Pending")}
                          style={{
                            padding: "0.45rem 0.9rem",
                            borderRadius: "0.65rem",
                            border: "1px solid rgba(148, 163, 184, 0.2)",
                            background: "transparent",
                            color: "var(--muted)",
                            cursor: "pointer",
                            fontWeight: 600,
                          }}
                        >
                          Reset
                        </button>
                      </div>
                    </div>
                  </div>
                </article>
              ))}
            </div>
          )}
        </aside>
      </section>

      {lastNotice && (
        <footer
          style={{
            marginTop: "3rem",
            padding: "1.5rem 2rem",
            borderRadius: "1.25rem",
            background: "rgba(15, 23, 42, 0.82)",
            border: "1px solid rgba(56, 189, 248, 0.3)",
            display: "flex",
            flexWrap: "wrap",
            gap: "1.5rem",
            alignItems: "center",
          }}
        >
          <div style={{ flex: 1, minWidth: "220px" }}>
            <strong style={{ display: "block", fontSize: "1.1rem", marginBottom: "0.35rem" }}>
              Latest notice issued to {lastNotice.plateNumber}
            </strong>
            <span style={{ color: "var(--muted)", fontSize: "0.9rem" }}>
              Captured at {new Date(lastNotice.timestamp).toLocaleString()} with confidence
              {(lastNotice.confidence * 100).toFixed(0)}%.
            </span>
          </div>
          <a
            href={lastNotice.evidence}
            download={`violation-${lastNotice.plateNumber}.jpg`}
            style={{
              padding: "0.85rem 1.5rem",
              borderRadius: "0.85rem",
              background: "var(--accent)",
              color: "#0f172a",
              fontWeight: 600,
              textDecoration: "none",
            }}
          >
            Download evidence frame
          </a>
        </footer>
      )}
    </main>
  );
}
