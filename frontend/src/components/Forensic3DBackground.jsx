import { useEffect, useRef } from "react";
import { CANVAS_RGB } from "../theme/colors.js";

// Precompute normalized icosahedron vertices & edges for a clean 3D neural-biometric mesh.
function buildGeodesicMesh() {
  const phi = (1 + Math.sqrt(5)) / 2;
  const rawVerts = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ];

  const verts = rawVerts.map(([x, y, z]) => {
    const len = Math.hypot(x, y, z);
    return [x / len, y / len, z / len];
  });

  const faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];

  const edgeSet = new Set();
  const edges = [];
  const addEdge = (a, b) => {
    const key = a < b ? `${a}-${b}` : `${b}-${a}`;
    if (!edgeSet.has(key)) {
      edgeSet.add(key);
      edges.push([a, b]);
    }
  };

  // Subdivide once into a finer geodesic biometric lattice.
  const midCache = new Map();
  const getMid = (i, j) => {
    const key = i < j ? `${i}-${j}` : `${j}-${i}`;
    if (midCache.has(key)) return midCache.get(key);
    const [x1, y1, z1] = verts[i];
    const [x2, y2, z2] = verts[j];
    const mx = (x1 + x2) * 0.5;
    const my = (y1 + y2) * 0.5;
    const mz = (z1 + z2) * 0.5;
    const len = Math.hypot(mx, my, mz) || 1;
    const idx = verts.length;
    verts.push([mx / len, my / len, mz / len]);
    midCache.set(key, idx);
    return idx;
  };

  faces.forEach(([a, b, c]) => {
    const ab = getMid(a, b);
    const bc = getMid(b, c);
    const ca = getMid(c, a);
    [
      [a, ab, ca],
      [b, bc, ab],
      [c, ca, bc],
      [ab, bc, ca],
    ].forEach(([i, j, k]) => {
      addEdge(i, j);
      addEdge(j, k);
      addEdge(k, i);
    });
  });

  return { verts, edges };
}

function buildParticles(count) {
  const items = [];
  for (let i = 0; i < count; i += 1) {
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    const radius = 1.25 + Math.random() * 1.45;
    items.push({
      x: radius * Math.sin(phi) * Math.cos(theta),
      y: radius * Math.sin(phi) * Math.sin(theta),
      z: radius * Math.cos(phi),
      size: 1.1 + Math.random() * 1.9,
      isCyan: i % 3 === 0,
      phase: Math.random() * Math.PI * 2,
    });
  }
  return items;
}

function rotatePoint([x, y, z], rx, ry) {
  // Rotate around Y axis
  const cosY = Math.cos(ry);
  const sinY = Math.sin(ry);
  const x1 = x * cosY + z * sinY;
  const z1 = -x * sinY + z * cosY;

  // Rotate around X axis
  const cosX = Math.cos(rx);
  const sinX = Math.sin(rx);
  const y2 = y * cosX - z1 * sinX;
  const z2 = y * sinX + z1 * cosX;

  return [x1, y2, z2];
}

export default function Forensic3DBackground() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const coarsePointer = window.matchMedia("(pointer: coarse)");
    let reduceMotion = motionQuery.matches;

    const { verts, edges } = buildGeodesicMesh();
    const particles = buildParticles(64);

    let width = 0;
    let height = 0;
    let dpr = 1;
    let targetMouseX = 0;
    let targetMouseY = 0;
    let smoothMouseX = 0;
    let smoothMouseY = 0;
    let rafId = 0;
    const startTime = performance.now();

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const handlePointerMove = (e) => {
      if (reduceMotion || coarsePointer.matches) return;
      targetMouseX = (e.clientX / Math.max(width, 1) - 0.5) * 2;
      targetMouseY = (e.clientY / Math.max(height, 1) - 0.5) * 2;
    };

    const handleMotionChange = () => {
      reduceMotion = motionQuery.matches;
      renderFrame(performance.now());
    };

    const renderFrame = (now) => {
      const elapsed = (now - startTime) * 0.001;
      ctx.clearRect(0, 0, width, height);

      if (!reduceMotion) {
        smoothMouseX += (targetMouseX - smoothMouseX) * 0.05;
        smoothMouseY += (targetMouseY - smoothMouseY) * 0.05;
      }

      const angleY = (reduceMotion ? 0.35 : elapsed * 0.16) + smoothMouseX * 0.35;
      const angleX = (reduceMotion ? 0.25 : Math.sin(elapsed * 0.22) * 0.18 + 0.22) + smoothMouseY * 0.28;

      const centerX = width * 0.5 + smoothMouseX * 18;
      const centerY = Math.min(height * 0.44, 380) + smoothMouseY * 14;
      const meshScale = Math.min(width, height) * (width < 640 ? 0.36 : 0.32);
      const fov = 3.2;

      const projectedVerts = verts.map((v) => {
        const [rx, ry, rz] = rotatePoint(v, angleX, angleY);
        const depth = fov / (fov - rz);
        return {
          x: centerX + rx * meshScale * depth,
          y: centerY + ry * meshScale * depth,
          z: rz,
        };
      });

      // Draw wireframe edges with depth-based emerald/cyan opacity
      ctx.lineWidth = 0.85;
      edges.forEach(([i, j]) => {
        const a = projectedVerts[i];
        const b = projectedVerts[j];
        const avgZ = (a.z + b.z) * 0.5;
        const alpha = Math.max(0.03, Math.min(0.24, 0.11 + avgZ * 0.09));
        ctx.strokeStyle = avgZ > 0.15
          ? `rgba(${CANVAS_RGB.accentPrimary}, ${alpha})`
          : `rgba(${CANVAS_RGB.accentSecondary}, ${alpha * 0.8})`;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      });

      // Draw subtle vertex nodes on front hemisphere
      projectedVerts.forEach((p) => {
        if (p.z > -0.1) {
          const alpha = Math.max(0.08, Math.min(0.45, 0.22 + p.z * 0.2));
          ctx.fillStyle = `rgba(${CANVAS_RGB.vertexHighlight}, ${alpha})`;
          ctx.beginPath();
          ctx.arc(p.x, p.y, 1.5, 0, Math.PI * 2);
          ctx.fill();
        }
      });

      // Depth-sorted ambient particles
      const projectedParticles = particles.map((pt) => {
        const orbitY = angleY * 0.65 + (reduceMotion ? 0 : elapsed * 0.04);
        const [rx, ry, rz] = rotatePoint([pt.x, pt.y, pt.z], angleX * 0.5, orbitY);
        const depth = fov / (fov - rz * 0.6);
        return {
          x: centerX + rx * meshScale * 1.12 * depth,
          y: centerY + ry * meshScale * 0.92 * depth,
          z: rz,
          size: pt.size * depth,
          isCyan: pt.isCyan,
          twinkle: reduceMotion ? 1 : 0.65 + 0.35 * Math.sin(elapsed * 1.8 + pt.phase),
        };
      });

      projectedParticles.sort((a, b) => a.z - b.z);
      projectedParticles.forEach((p) => {
        const alpha = Math.max(0.08, Math.min(0.55, (0.28 + p.z * 0.12) * p.twinkle));
        ctx.fillStyle = p.isCyan
          ? `rgba(${CANVAS_RGB.accentSecondary}, ${alpha})`
          : `rgba(${CANVAS_RGB.accentPrimary}, ${alpha})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, Math.max(0.8, p.size), 0, Math.PI * 2);
        ctx.fill();
      });

      if (!reduceMotion) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    resize();
    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    motionQuery.addEventListener("change", handleMotionChange);

    if (reduceMotion) {
      renderFrame(performance.now());
    } else {
      rafId = window.requestAnimationFrame(renderFrame);
    }

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", handlePointerMove);
      motionQuery.removeEventListener("change", handleMotionChange);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 opacity-85"
    />
  );
}
