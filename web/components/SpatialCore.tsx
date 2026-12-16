"use client";

import { useEffect, useRef } from "react";
import * as THREE from "three";

export function SpatialCore({ active, busy }: { active: boolean; busy: boolean }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const busyRef = useRef(busy);
  busyRef.current = busy;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !active) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    } catch {
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.1, 100);
    camera.position.z = 5.6;

    const group = new THREE.Group();
    scene.add(group);

    const outer = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.42, 1),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.18 })
    );
    const inner = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.64, 2),
      new THREE.MeshBasicMaterial({ color: 0x8b5cf6, wireframe: true, transparent: true, opacity: 0.3 })
    );
    group.add(outer, inner);

    const count = 140;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = 1.95 + Math.random() * 1.4;
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      pos[i * 3 + 2] = r * Math.cos(phi);
    }
    const ptsGeo = new THREE.BufferGeometry();
    ptsGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const particles = new THREE.Points(
      ptsGeo,
      new THREE.PointsMaterial({ color: 0x7dd3fc, size: 0.028, transparent: true, opacity: 0.5 })
    );
    group.add(particles);

    let tx = 0;
    let ty = 0;
    let energy = 0;
    const onMove = (e: PointerEvent) => {
      tx = (e.clientX / window.innerWidth - 0.5) * 0.9;
      ty = (e.clientY / window.innerHeight - 0.5) * 0.7;
    };
    const onKey = () => {
      energy = Math.min(1, energy + 0.2);
    };
    const onResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("keydown", onKey, { passive: true });
    window.addEventListener("resize", onResize);

    const clock = new THREE.Clock();
    let raf = 0;
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(clock.getDelta(), 0.05);
      energy = Math.max(0, energy - dt * 0.85);
      const boost = 1 + energy * 1.7 + (busyRef.current ? 2.4 : 0);

      group.rotation.y += (tx * 0.8 - group.rotation.y) * 0.04;
      group.rotation.x += (ty * 0.6 - group.rotation.x) * 0.04;

      outer.rotation.y += dt * 0.16 * boost;
      outer.rotation.x += dt * 0.08 * boost;
      inner.rotation.y -= dt * 0.3 * boost;
      inner.rotation.z += dt * 0.2 * boost;
      particles.rotation.y += dt * 0.06 * boost;

      const s = 1 + Math.sin(clock.elapsedTime * (busyRef.current ? 4.5 : 1.8)) * (busyRef.current ? 0.07 : 0.025);
      inner.scale.setScalar(s);
      renderer.render(scene, camera);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onResize);
      renderer.dispose();
    };
  }, [active]);

  if (!active) return null;
  return <canvas ref={canvasRef} className="fixed inset-0 z-0 pointer-events-none opacity-85" />;
}
