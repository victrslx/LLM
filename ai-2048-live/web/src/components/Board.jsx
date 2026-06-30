import React from "react";

export default function Board({ board }) {
  return (
    <div className="board">
      {board.map((v, i) => (
        <div key={i} className={"cell " + (v ? "filled" : "")}>
          {v ? v : ""}
        </div>
      ))}
    </div>
  );
}
