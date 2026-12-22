"use strict";
(() => {
    const byId = id => document.getElementById(id);
    const data = JSON.parse(byId("measurements").textContent);
    const fmt = (v, places=2) => v.toLocaleString("ru-RU", {
        minimumFractionDigits:places, maximumFractionDigits:places
    }).replace("-", "−");
    const int = n => fmt(n, 0);
    const sign = (v, p=2) => (v > 0 ? "+" : "") + fmt(v,p);
    const interval = (bounds, scale=1) => "[" + bounds.map(x => sign(x*scale)).join(", ") + "]";
    const set = (id, value) => { byId(id).textContent = value; };
    const value = id => byId(id).value;
    const listen = (id, fn, event="change") => byId(id).addEventListener(event,fn);

    function bars(place, labels, values, show, limit, highlight) {
        const plot = byId(place);
        if (!plot.children.length) {
            labels.forEach(() => {
                const row = document.createElement("div");
                row.className = "bar";
                row.innerHTML = '<span></span><strong></strong><span class="track" aria-hidden="true"><span class="fill"></span></span>';
                plot.append(row);
            });
        }
        labels.forEach((label,i) => {
            const row = plot.children[i];
            row.children[0].textContent = label;
            row.children[1].textContent = show(values[i],i);
            const fill = row.lastElementChild.firstElementChild;
            fill.className = "fill " + (i === highlight ? "green" : "");
            fill.style.width = (100*values[i]/limit) + "%";
        });
    }

    function methods() {
        const key = value("metric");
        const values = data.translation.map(r => r[key]);
        const mode = {
            calls: [int,44696,0,"Число запросов рассчитано по готовым переводам. По сравнению с полным перебором экономия составляет 26 166 запросов, или 58,5%. Время не измеряли."],
            chrf2: [v => fmt(v,4),22,5,"Чем выше chrF2, тем точнее совпадают группы символов с эталоном. Все шесть оценок получены на одних и тех же 5 587 сегментах валидации."],
            vs_e1: [v => sign(v,4),5,5,"Прирост в пунктах chrF2 к E1 шага 384. Для одного перевода достаточно сократить циклы, в остальных вариантах перед этим выбирают один из ответов."]
        }[key];
        bars("methods", data.translation.map(d => d.method),values,mode[0],mode[1],mode[2]);
        set("methodNote",mode[3]);
    }

    function work() {
        const chosen = data.works.find(r => r.work === value("work"));
        const box = byId("workOutput");
        const d = data.translation;
        const r = chosen || {n:d[0].n,e1_384:d[0].chrf2,fixed:d[4].chrf2,selected:d[5].chrf2,
            vs_e1:d[5].vs_e1,vs_fixed:d[5].chrf2-d[4].chrf2,selected_calls:d[5].calls,fixed_calls:d[4].calls};
        const line = document.createElement("p");
        line.append(int(r.n)+" строк. Одиночный E1 получил "+fmt(r.e1_384,4)+", исходный порядок с порогом 20% дал "+
            fmt(r.fixed,4)+", а подбор на остальных произведениях дал ");
        const score = document.createElement("strong");
        score.textContent = fmt(r.selected,4)+" chrF2";
        line.append(score,". Разница к E1 составляет "+sign(r.vs_e1,4)+", к исходному порядку ");
        const delta = document.createElement("strong");
        delta.textContent = sign(r.vs_fixed,4);
        if (r.vs_fixed < 0) delta.className = "loss";
        line.append(delta,".");
        const note = document.createElement("p");
        note.className = "meta";
        note.textContent = "Потребовалось бы "+int(r.selected_calls)+" запросов вместо "+int(r.fixed_calls)+". "+
            (chosen ? "Первые два варианта в очереди — "+r.order.split(" ").slice(0,2).map(s => s.toUpperCase().replace("_"," · ")).join(" и ")+"."
                    : "Относительно прежнего порядка выиграли 11 файлов из 12. На GV03sb оценка немного снизилась. Общий балл рассчитан по объединённым ответам.");
        box.replaceChildren(line,note);
    }

    function references() {
        const panel = value("panel");
        const r = data.stages[panel];
        const values = [r.one,...r.policies.map(v=>v[1])];
        const isModel = panel === "e1_e2";
        bars("verses",["Без добавочных запросов","25 вторых","20 вторых и 5 третьих","15 вторых и 10 третьих"],
             values,v=>fmt(v*100)+"%",isModel ? .14 : .05,values.indexOf(Math.min(...values)));
        const difference = r.policies[1][0]-r.policies[0][0];
        set("verseNote",(isModel ? "Расхождение с двумя контрольными версиями" : "Доля неверных выборов стиха")+
            ". Меньше — лучше. Из "+int(r.n)+" решений "+int(r.policies[0][0])+" ошибок при 25 вторых и "+
            int(r.policies[1][0])+" при схеме 20 + 5. Разница "+sign(100*difference/r.n)+" п. п. "+
            interval(r.interval,100)+". "+(isModel ? "При расчёте исключены "+int(r.ties)+" контрольных ничьих.":"Интервал рассчитан по 204 парам стихов."));
    }

    function roles() {
        const system = value("system"), order=value("order"), method=value("policy");
        const c = data.cases[system][order];
        const r = data.restore[system][method];
        bars("cases",["Исходный выбор","Вычесть оценку без окончаний","Обменять окончания"],c.correct,
             v=>int(v)+" / "+int(c.n),c.n, c.correct.indexOf(Math.max(...c.correct)));
        set("caseNote","Число верных выборов из двух готовых ответов. "+
            (order==="natural" ? "Обмен окончаний подошёл для 16 из 46 событий. В остальных сохранили исходный выбор."
              : "Сравнение с обменом окончаний требует второго входа с обратным направлением действия. Шаблоны связаны попарно."));
        bars("free",["Исходно верно","Верно после подстановки","Участник пропущен","Направление неясно","Роли поменялись"],
            [r.base,r.preserved,r.missing,r.unclear,r.reversed],v=>int(v)+" / "+r.n,r.n,1);
        set("freeNote","Замены — "+r.changes+", новых попаданий — "+r.gains+", потерь — "+r.losses+
            ". Разница "+sign((r.preserved-r.base)*100/r.n)+" п. п. "+interval(r.interval,100)+
            " по группам произведений. "+(method==="supplied" ? "Обе английские формы взяты из ключа." : "Готовые английские формы из ключа не использованы.")+
            " Оценку направления дал ИИ.");
    }
    function checkBudget() {
        const n = value("budget");
        byId("reserve").max = n;
        byId("reserve").value = data.review[n].q;
        set("max", n);
        queue();
    }

    function queue() {
        const n = value("budget"), k = Number(value("reserve"));
        const d = data.review[n], [total,offered,missed,other] = d.curve[k];
        set("reserveNumber",k+" / "+n);
        byId("standard").disabled = k===d.q;
        bars("queue",["Одна общая очередь","Пересечения в приоритете","Пересечения и резерв"],
            [d.base[0],d.priority[0],total],v=>fmt(v),n==="67"?44:80,2);
        set("queueNote","Среди "+fmt(total)+" расхождений ожидается "+fmt(offered)+
            " по непустым ответам, "+fmt(missed)+" подтверждённых пропусков и "+
            fmt(other)+" пустых ответов без большинства. Дробные значения получены при усреднении ничьих.");
        set("queueCheck","Изменение к общей очереди при резерве "+k+" из "+n+" — "+
            sign(total-d.base[0])+(k===d.q ? ". Парный 95%-й интервал по 26 произведениям "+interval(d.interval)+"."
             : ". Это дополнительный расчёт. Парный интервал получен только для исходной квоты "+d.q+"."));
        set("sensitivity","На оставшихся 913 словах при исходной квоте "+d.q+" из "+n+
            " результат меняется с "+fmt(d.removed[0][0])+" до "+fmt(d.removed[1][0])+
            ". "+(n==="67" ? "Преимущество исчезает." : "Разница сокращается."));
    }

    function polarity() {
        const d = data.polarity;
        const w = Number(value("deleteWeight"));
        set("share",w+"%");
        byId("equalWeight").disabled = w === 50;
        const weighted = ["two", "english", "joint"].map(k => w*d.delete[k] + (100-w)*d.insert[k]);
        bars("errorsByEdit", ["Среднее двух chrF2","Согласие двух переводов","Оригинал и два перевода"],
             weighted,v=>fmt(v)+"%",36,weighted.indexOf(Math.min(...weighted)));
        const gained = d.insert.two-d.insert.joint, lost = d.delete.joint-d.delete.two;
        set("editNote","При весе вставки "+(100-w)+"% и потери "+w+"% разница между тремя сигналами и двумя chrF2 составляет "+
            sign(weighted[2]-weighted[0])+" п. п. Меньше ошибок — лучше. Когда вес потери превышает "+
            fmt(100*gained/(gained+lost),1)+"%, преимущество переходит к исходной метрике.");
    }

    function mixedRoles() {
        const system = value("mixedSystem"), sample = value("mixedSample");
        const r = data.mixed[system][sample];
        const [before, after] = r.generated;
        const ratio = v=>int(v)+" / "+int(r.n);
        bars("mixedChoice",["Только актив","Сумма по двум залогам","Обмен окончаний"],
             r.ready,ratio,r.n,r.ready.indexOf(Math.max(...r.ready)));
        const free = [before.correct,after.correct];
        bars("mixedGenerated",["В исходном порядке","Субъект поставлен раньше"],
             free,ratio,r.n,free[0]===free[1] ? -1 : free.indexOf(Math.max(...free)));
        set("choiceNote","Изменение к активу при двух залогах "+sign(100*(r.ready[1]-r.ready[0])/r.n)+
            " п. п., при обмене окончаниями "+sign(100*(r.ready[2]-r.ready[0])/r.n)+" п. п. По исходному входу верный выбор в активе и верное действие в переводе совпали в "+int(r.both)+" из "+int(r.n)+" случаев.");
        set("mixedNote","Доля строгих совпадений изменилась с "+fmt(100*before.correct/r.n)+"% до "+
            fmt(100*after.correct/r.n)+"%. Число фраз с обратным направлением действия — "+int(before.reversed)+" → "+int(after.reversed)+
            ". Вне заданной грамматики — "+int(before.unknown)+" → "+int(after.unknown)+".");
    }

    function votes() {
        const budget=value("voteBudget"), key=value("voteMeasure");
        const r = data.panels[budget][key];
        const limit = key==="omission" ? 25 : 65;
        bars("extraVotes",["Два голоса · 160","Случайная четверть · 220","Спорная четверть · 220","Пять голосов · 400"],
             r.counts,v=>fmt(v),limit,r.counts.indexOf(Math.max(...r.counts)));
        set("voteNote","При бюджете "+budget+" изменение к двум голосам при выборе спорной четверти составляет "+
            sign(r.counts[2]-r.counts[0])+". Парный интервал 95% по 26 произведениям "+interval(r.interval)+
            ". Относительно пяти голосов разница "+sign(r.counts[2]-r.counts[3])+
            ". Для случайной четверти показано среднее по 10 000 вариантам.");
    }

    listen("deleteWeight",polarity,"input");
    listen("equalWeight",()=>{byId("deleteWeight").value=50;polarity();},"click");
    ["mixedSystem","mixedSample"].forEach(id=>listen(id,mixedRoles));
    ["voteBudget","voteMeasure"].forEach(id=>listen(id,votes));
    polarity();
    mixedRoles();
    votes();

    function hypotheses() {
        const group = value("tenGroup"), level = value("tenLevel");
        const labels = {gain:"Улучшение",loss:"Ухудшение",uncertain:"Неясно"};
        const counts = {gain:0,loss:0,uncertain:0};
        const full = level === "ci995";
        set("tenBand",full ? "Интервал 99,5%" : "Интервал 95%");
        data.ten.forEach(r => {
            const row = document.querySelector('[data-endpoint="'+r.key+'"]');
            row.hidden = Boolean(group && r.key[1] !== group);
            const status = full ? r.verdict995 : r.verdict95;
            row.querySelector(".trial-ci").textContent = interval(r[level],r.scale);
            const result = row.querySelector(".interpretation");
            result.textContent = labels[status];
            result.dataset.status = status;
            if (!row.hidden) counts[status]++;
        });
        set("tenSummary","Улучшений "+counts.gain+" · Ухудшений "+counts.loss+" · Неясно "+counts.uncertain);
        set("tenHint",(full ?
            "Более широкий интервал учитывает десять запланированных сравнений по принципу Бонферрони. При фильтрации тем поправка сохраняется. " :
            "Интервал 95% относится к одной проверке. Для всей серии можно выбрать более строгую границу. ")+
            "Для каждой разницы выполнено 10 000 парных пересборок указанных групп. Если интервал включает ноль, направление эффекта остаётся открытым.");
    }

    ["tenGroup","tenLevel"].forEach(id=>listen(id,hypotheses));
    hypotheses();

    let expanded = false;
    const records = Array.from(byId("runs").children);
    function search() {
        const q = value("query").trim().toLowerCase().replace(/ё/g,"е");
        const group = value("topic");
        let matches=0;
        for (const row of records) {
            const full = (row.dataset.run +" "+ row.dataset.topic +" "+ row.dataset.keywords).toLowerCase().replace(/ё/g,"е");
            const code = row.querySelector("strong").textContent.toLowerCase();
            const match = /^(c[1-8][a-z]?|[be][012])$/.test(q) ? code===q : full.includes(q);
            const keep = (!group || row.dataset.topic===group) && match;
            if (keep) matches++;
            row.hidden = !keep || (!expanded && matches>8);
        }
        byId("more").hidden = matches<=8;
        set("more", expanded ? "Свернуть журнал" : "Показать все найденные записи");
        byId("clear").disabled = !(q || group);
        set("matches",matches ? "Показано "+(expanded ? matches : Math.min(matches,8))+" из "+matches+"."
                              : "Совпадений нет. Измените запрос или сбросьте фильтр.");
    }

    function filter() {expanded=false;search();}
    if (data.works) {
        data.works.forEach(w=>byId("work").add(new Option(w.work,w.work)));
        listen("work",work);
        listen("metric",methods);
        methods();
        work();
    }
    listen("panel",references);
    ["system","order","policy"].forEach(id=>listen(id,roles));
    listen("budget",checkBudget);
    listen("reserve",queue,"input");
    listen("standard",checkBudget,"click");
    records.forEach(row=>{row.dataset.keywords = Array.from(row.children).map(x=>x.textContent).join(" ");});
    listen("query",filter,"input");
    listen("topic",filter);
    listen("clear",()=>{byId("query").value="";byId("topic").value="";filter();byId("query").focus();},"click");
    listen("more",()=>{expanded=!expanded;search();if (!expanded) byId("journal").scrollIntoView();},"click");
    references();
    roles();
    checkBudget();
    search();
})();
