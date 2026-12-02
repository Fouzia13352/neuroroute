import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NeuroRoute — Self-Optimizing AI Inference Architecture",
  description:
    "Dynamic per-query DAG routing, SLA-constrained Pareto optimization, online bandit learning, and multi-signal confidence escalation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        {children}
      </body>
    </html>
  );
}
