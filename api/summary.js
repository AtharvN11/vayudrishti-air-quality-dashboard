const fs = require('fs');
const path = require('path');

module.exports = function handler(req, res) {
  try {
    const filePath = path.join(process.cwd(), 'public', 'results', 'summary.json');
    const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
    const mode = req.query?.mode === 'sample' ? 'sample' : 'full';
    const city = req.query?.city;
    const summary = data[mode] || data.full;

    if (city && city !== 'all') {
      const cityGeo = (summary.cities_geo || []).find((c) => c.city === city);
      return res.status(200).json({
        mode,
        filtered_city: city,
        city_metrics: cityGeo || null,
        summary,
      });
    }
    return res.status(200).json({
      mode,
      generated_at: data.generated_at,
      summary,
      data_dictionary: data.data_dictionary,
      naqi_breakpoints: data.naqi_breakpoints,
    });
  } catch (err) {
    return res.status(500).json({ error: 'Failed to load summary.json', detail: String(err) });
  }
};
