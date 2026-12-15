import { useEffect, useRef, useState } from "react";
import { motion, useMotionValue, useSpring, useTransform } from "motion/react";

export default function TiltCard3D({
  children,
  className = "",
  maxTilt = 6,
  id,
}) {
  const cardRef = useRef(null);
  const [tiltEnabled, setTiltEnabled] = useState(false);

  const normX = useMotionValue(0.5);
  const normY = useMotionValue(0.5);
  const spotOpacity = useMotionValue(0);

  const springConfig = { stiffness: 220, damping: 24, mass: 0.6 };
  const smoothX = useSpring(normX, springConfig);
  const smoothY = useSpring(normY, springConfig);
  const smoothSpotOpacity = useSpring(spotOpacity, { stiffness: 240, damping: 28 });

  const rotateY = useTransform(smoothX, [0, 1], [-maxTilt, maxTilt]);
  const rotateX = useTransform(smoothY, [0, 1], [maxTilt, -maxTilt]);

  const spotLeft = useTransform(smoothX, (v) => `${(v * 100).toFixed(1)}%`);
  const spotTop = useTransform(smoothY, (v) => `${(v * 100).toFixed(1)}%`);
  const spotlightBg = useTransform(
    [spotLeft, spotTop],
    ([lx, ty]) =>
      `radial-gradient(420px circle at ${lx} ${ty}, rgba(52, 211, 153, 0.14), rgba(34, 211, 238, 0.06) 46%, transparent 72%)`
  );

  useEffect(() => {
    const hoverQuery = window.matchMedia("(hover: hover) and (pointer: fine)");
    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => setTiltEnabled(hoverQuery.matches && !motionQuery.matches);
    sync();
    hoverQuery.addEventListener("change", sync);
    motionQuery.addEventListener("change", sync);
    return () => {
      hoverQuery.removeEventListener("change", sync);
      motionQuery.removeEventListener("change", sync);
    };
  }, []);

  const handlePointerMove = (e) => {
    if (!tiltEnabled || !cardRef.current) return;
    const rect = cardRef.current.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    normX.set(px);
    normY.set(py);
    spotOpacity.set(1);
  };

  const handlePointerLeave = () => {
    normX.set(0.5);
    normY.set(0.5);
    spotOpacity.set(0);
  };

  return (
    <div style={{ perspective: 1000 }} className="w-full">
      <motion.div
        ref={cardRef}
        id={id}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        style={
          tiltEnabled
            ? { rotateX, rotateY, transformStyle: "preserve-3d" }
            : undefined
        }
        className={`relative overflow-hidden ${className}`}
      >
        {tiltEnabled && (
          <motion.div
            aria-hidden="true"
            style={{ background: spotlightBg, opacity: smoothSpotOpacity }}
            className="pointer-events-none absolute inset-0 z-0 rounded-[inherit]"
          />
        )}
        <div className="relative z-10">{children}</div>
      </motion.div>
    </div>
  );
}
