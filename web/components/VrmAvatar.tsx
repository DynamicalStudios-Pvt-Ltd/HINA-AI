"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";

function lerpBone(node: THREE.Object3D | null | undefined, axis: "x" | "y" | "z", target: number, alpha: number) {
  if (node) node.rotation[axis] += (target - node.rotation[axis]) * alpha;
}

export function VrmAvatar({
  visible,
  busy,
  speaking,
  modelUrl = "/assets/hina.vrm",
}: {
  visible: boolean;
  busy: boolean;
  speaking: boolean;
  modelUrl?: string;
}) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const busyRef = useRef(busy);
  const speakRef = useRef(speaking);
  const waveUntilRef = useRef(0);
  const moodUntilRef = useRef(0);
  busyRef.current = busy;
  speakRef.current = speaking;

  const [pct, setPct] = useState(0);
  const [loaded, setLoaded] = useState(false);

  const triggerWave = () => {
    const now = performance.now();
    waveUntilRef.current = now + 2200;
    moodUntilRef.current = now + 2500;
  };

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !visible) return;

    const w = host.clientWidth || 260;
    const h = host.clientHeight || 360;
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, w / h, 0.1, 30);
    camera.position.set(0, 1.32, 1.72);
    camera.lookAt(0, 1.24, 0);

    const amb = new THREE.AmbientLight(0xffffff, 0.85);
    const key = new THREE.DirectionalLight(0xfff6ee, 1.45);
    key.position.set(1.2, 2.2, 2.4);
    const rim = new THREE.DirectionalLight(0x38bdf8, 0.9);
    rim.position.set(-1.4, 1.5, -1.5);
    scene.add(amb, key, rim);

    const lookTarget = new THREE.Object3D();
    lookTarget.position.set(0, 1.42, 2.0);
    scene.add(lookTarget);

    const onMove = (e: PointerEvent) => {
      const nx = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      const ny = -((e.clientY / Math.max(1, window.innerHeight)) * 2 - 1);
      lookTarget.position.set(nx * 0.7, 1.35 + ny * 0.35, 2.2);
    };
    window.addEventListener("pointermove", onMove, { passive: true });

    setLoaded(false);
    setPct(0);
    let vrm: VRM | null = null;
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    loader.load(
      modelUrl || "/assets/hina.vrm",
      (gltf) => {
        const nextVrm = gltf.userData.vrm as VRM;
        VRMUtils.removeUnnecessaryVertices(gltf.scene);
        VRMUtils.combineSkeletons(gltf.scene);
        if (nextVrm.meta?.metaVersion === "0") VRMUtils.rotateVRM0(nextVrm);
        nextVrm.scene.traverse((o) => {
          o.frustumCulled = false;
        });
        scene.add(nextVrm.scene);
        if (nextVrm.lookAt) nextVrm.lookAt.target = lookTarget;
        vrm = nextVrm;
        setLoaded(true);
      },
      (xhr) => {
        if (xhr.total) setPct(Math.round((xhr.loaded / xhr.total) * 100));
      }
    );

    const clock = new THREE.Clock();
    let raf = 0;
    let nextBlink = 2.4;

    const tick = () => {
      raf = requestAnimationFrame(tick);
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.elapsedTime;
      const alpha = Math.min(1, dt * 6);
      const now = performance.now();

      if (vrm) {
        const hum = vrm.humanoid;
        const spine = hum?.getNormalizedBoneNode("spine");
        const chest = hum?.getNormalizedBoneNode("chest");
        const head = hum?.getNormalizedBoneNode("head");
        const ls = hum?.getNormalizedBoneNode("leftShoulder");
        const rs = hum?.getNormalizedBoneNode("rightShoulder");
        const lua = hum?.getNormalizedBoneNode("leftUpperArm");
        const rua = hum?.getNormalizedBoneNode("rightUpperArm");
        const lfa = hum?.getNormalizedBoneNode("leftLowerArm");
        const rfa = hum?.getNormalizedBoneNode("rightLowerArm");
        const lh = hum?.getNormalizedBoneNode("leftHand");
        const rh = hum?.getNormalizedBoneNode("rightHand");

        // Natural relaxed idle pose with damped shoulders and steady hands
        let luaX = 0.05, luaZ = -1.24, lfaZ = -0.14, lfaX = 0;
        let ruaX = 0.05, ruaZ = 1.24, rfaZ = 0.14, rfaX = 0;
        const spineX = Math.sin(t * 1.4) * 0.012;
        const spineZ = 0;
        const chestX = Math.sin(t * 1.8) * 0.015;
        let headX = Math.sin(t * 1.1) * 0.018;
        const headY = Math.sin(t * 0.5) * 0.04;
        let headZ = Math.sin(t * 0.35) * 0.02;

        if (busyRef.current) {
          // Focused thinking/coding posture while working
          luaX = -0.45;
          luaZ = -0.95;
          lfaZ = -0.95;
          lfaX = -0.35;
          ruaZ = 0.78;
          ruaX = -0.72;
          rfaZ = 1.35;
          rfaX = -0.42;
          headZ = 0.08;
          headX = -0.05;
        } else if (now < waveUntilRef.current) {
          // Gentle wave only when clicked
          ruaZ = 0.38 + Math.sin(t * 4.2) * 0.12;
          ruaX = -0.3;
          rfaZ = 0.42;
          rfaX = -0.1;
        } else if (speakRef.current) {
          // Subtle conversational nod while speaking
          headX += Math.sin(t * 5.0) * 0.025;
        }

        lerpBone(ls, "z", -0.08, alpha);
        lerpBone(rs, "z", 0.08, alpha);
        lerpBone(lua, "x", luaX, alpha);
        lerpBone(lua, "z", luaZ, alpha);
        lerpBone(rua, "x", ruaX, alpha);
        lerpBone(rua, "z", ruaZ, alpha);
        lerpBone(lfa, "z", lfaZ, alpha);
        lerpBone(lfa, "x", lfaX, alpha);
        lerpBone(rfa, "z", rfaZ, alpha);
        lerpBone(rfa, "x", rfaX, alpha);
        lerpBone(lh, "z", 0, alpha);
        lerpBone(rh, "z", 0, alpha);
        lerpBone(spine, "x", spineX, alpha);
        lerpBone(spine, "z", spineZ, alpha);
        lerpBone(chest, "x", chestX, alpha);
        lerpBone(head, "x", headX, alpha);
        lerpBone(head, "y", headY, alpha);
        lerpBone(head, "z", headZ, alpha);

        // Blinking, mood, and voice lip-sync
        const em = vrm.expressionManager;
        if (em) {
          if (t >= nextBlink) {
            em.setValue("blink", 1);
            if (t >= nextBlink + 0.12) {
              em.setValue("blink", 0);
              nextBlink = t + 2.5 + Math.random() * 2.5;
            }
          }
          em.setValue("aa", speakRef.current ? 0.35 + Math.abs(Math.sin(t * 14)) * 0.5 : 0);
          const excited = now < moodUntilRef.current;
          em.setValue("happy", excited ? 0.85 : busyRef.current ? 0.15 : 0.3);
        }
        vrm.update(dt);
      }

      renderer.render(scene, camera);
    };
    tick();

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onMove);
      renderer.dispose();
    };
  }, [visible, modelUrl]);

  if (!visible) return null;

  return (
    <div className="fixed bottom-20 right-4 w-[260px] h-[360px] z-20 select-none flex flex-col items-center pointer-events-none">
      {!loaded && (
        <div className="mt-24 px-3 py-1.5 rounded-full bg-black/60 border border-white/10 text-[11px] text-sky-300 backdrop-blur-md">
          Loading H.I.N.A 3D ({pct}%)...
        </div>
      )}
      <div
        ref={hostRef}
        onClick={triggerWave}
        title="Click H.I.N.A to wave"
        className="w-full h-full pointer-events-auto cursor-pointer"
      />
      {loaded && busy && (
        <div className="-mt-4 px-2.5 py-0.5 rounded-full bg-sky-500/15 border border-sky-400/30 text-[10.5px] text-sky-200 backdrop-blur-md">
          Working on it...
        </div>
      )}
    </div>
  );
}
