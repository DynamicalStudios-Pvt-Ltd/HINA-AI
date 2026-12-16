import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-sans" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "H.I.N.A — Neural Studio",
  description: "Spatial 3D AI workspace, multi-agent blueprints, browser, coder, and neural voice.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${mono.variable} dark`}>
      <body className="bg-[#050508] text-zinc-100 antialiased selection:bg-sky-500/30 selection:text-sky-100 overflow-hidden">
        {children}
      </body>
    </html>
  );
}
