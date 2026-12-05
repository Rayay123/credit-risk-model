const results=await fetch("data/results.json").then(response=>response.json());
const best=results.models.find(model=>model.model===results.best_model);
const percent=value=>d3.format(".1%")(+value);

const metricData=[
  ["Best model",results.best_model],
  ["ROC-AUC",d3.format(".3f")(best.roc_auc)],
  ["Default recall",percent(best.recall)],
  ["Test loans",d3.format(",")(results.dataset.test_loans)],
];

d3.select("#metrics")
  .selectAll("article")
  .data(metricData)
  .join("article")
  .attr("class","metric")
  .html(d=>`<span>${d[0]}</span><strong>${d[1]}</strong>`);

const tooltip=d3.select(".tooltip");

function showTooltip(event,html){
  tooltip
    .style("left",`${event.clientX+14}px`)
    .style("top",`${event.clientY+14}px`)
    .style("opacity",1)
    .html(html);
}

function hideTooltip(){ tooltip.style("opacity",0); }

function drawGradeChart(){
  const data=results.grade_risk;
  const width=620;
  const height=360;
  const margin={top:24,right:24,bottom:46,left:62};
  const svg=d3.select("#grade-chart").append("svg").attr("viewBox",`0 0 ${width} ${height}`);
  const x=d3.scalePoint(data.map(d=>d.grade),[margin.left,width-margin.right]).padding(.5);
  const y=d3.scaleLinear([0,d3.max(data,d=>Math.max(d.observed,d.predicted))*.12===0 ? .4 : d3.max(data,d=>Math.max(d.observed,d.predicted))*1.2],[height-margin.bottom,margin.top]);
  const series=[
    {key:"observed",label:"Observed",color:"#2457d6"},
    {key:"predicted",label:"Predicted",color:"#df7b35"},
  ];

  svg.append("g").attr("class","axis").attr("transform",`translate(0,${height-margin.bottom})`).call(d3.axisBottom(x));
  svg.append("g").attr("class","axis").attr("transform",`translate(${margin.left},0)`).call(d3.axisLeft(y).ticks(6,"%"));
  svg.append("text").attr("x",18).attr("y",18).attr("fill","#5c667a").attr("font-size",12).text("Default rate");

  series.forEach((item,index)=>{
    svg.append("path")
      .datum(data)
      .attr("fill","none")
      .attr("stroke",item.color)
      .attr("stroke-width",2.5)
      .attr("d",d3.line().x(d=>x(d.grade)).y(d=>y(d[item.key])));

    svg.selectAll(`circle.${item.key}`)
      .data(data)
      .join("circle")
      .attr("class",item.key)
      .attr("cx",d=>x(d.grade))
      .attr("cy",d=>y(d[item.key]))
      .attr("r",5)
      .attr("fill",item.color)
      .on("pointermove",(event,d)=>showTooltip(event,`Grade ${d.grade}<br>${item.label}: <strong>${percent(d[item.key])}</strong><br>${d3.format(",")(d.loans)} test loans`))
      .on("pointerleave",hideTooltip);

    const legend=svg.append("g").attr("transform",`translate(${margin.left+index*118},${height-10})`);
    legend.append("circle").attr("r",5).attr("fill",item.color);
    legend.append("text").attr("x",10).attr("y",4).attr("font-size",12).attr("fill","#5c667a").text(item.label);
  });
}

function drawFeatureChart(){
  const data=[...results.top_logistic_features].sort((a,b)=>a.coefficient-b.coefficient);
  const width=620;
  const height=430;
  const margin={top:20,right:30,bottom:42,left:210};
  const svg=d3.select("#feature-chart").append("svg").attr("viewBox",`0 0 ${width} ${height}`);
  const extent=d3.max(data,d=>Math.abs(d.coefficient));
  const x=d3.scaleLinear([-extent,extent],[margin.left,width-margin.right]);
  const y=d3.scaleBand(data.map(d=>d.feature),[height-margin.bottom,margin.top]).padding(.25);

  svg.append("line")
    .attr("x1",x(0)).attr("x2",x(0))
    .attr("y1",margin.top).attr("y2",height-margin.bottom)
    .attr("stroke","#9ca5b8");

  svg.selectAll("rect")
    .data(data)
    .join("rect")
    .attr("x",d=>x(Math.min(0,d.coefficient)))
    .attr("y",d=>y(d.feature))
    .attr("width",d=>Math.abs(x(d.coefficient)-x(0)))
    .attr("height",y.bandwidth())
    .attr("rx",3)
    .attr("fill",d=>d.coefficient>=0 ? "#df7b35" : "#2457d6")
    .on("pointermove",(event,d)=>showTooltip(event,`${d.feature}<br>Coefficient: <strong>${d.coefficient}</strong>`))
    .on("pointerleave",hideTooltip);

  svg.append("g").attr("class","axis").attr("transform",`translate(0,${height-margin.bottom})`).call(d3.axisBottom(x).ticks(5));
  svg.append("g").attr("class","axis").attr("transform",`translate(${margin.left},0)`).call(d3.axisLeft(y));
}

drawGradeChart();
drawFeatureChart();

